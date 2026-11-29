"""Soft regional attention on words already present in an authored SDXL prompt."""

import cv2
import numpy as np
import torch

WORDS = {
    "water": ("bay", "water"),
    "quay": ("quay", "promenade", "docks", "seawall"),
    "buildings": ("warehouses", "houses", "customs hall", "library", "observatory", "lighthouse", "sheds"),
}


def token_columns(tokenizer, prompt, words=WORDS):
    ids = tokenizer(
        prompt, padding="max_length", truncation=True, max_length=tokenizer.model_max_length
    ).input_ids
    result = {}
    for region, phrases in words.items():
        positions = set()
        for word in phrases:
            chunk = tokenizer(word, add_special_tokens=False).input_ids
            for i in range(len(ids) - len(chunk) + 1):
                if ids[i : i + len(chunk)] == chunk:
                    positions.update(range(i, i + len(chunk)))
        result[region] = sorted(positions)
    return result


class LayoutBias:
    def __init__(self, pipe, prompt, masks, strength=1.5, words=WORDS):
        a, b = [token_columns(tok, prompt, words) for tok in (pipe.tokenizer, pipe.tokenizer_2)]
        self.columns = {k: sorted(set(a[k]) & set(b[k])) for k in words}
        if any(not col for col in self.columns.values()):
            raise ValueError("Regional words must occur at matching positions in both text sequences")
        self.masks = masks
        self.active = True
        self.strength = strength
        self.cache = {}
        self.sizes = set()
        self.calls = 0
        processors = {}
        for k, original in pipe.unet.attn_processors.items():
            processors[k] = RegionalProcessor(original, self) if ".attn2." in k else original
        pipe.unet.set_attn_processor(processors)

    def bias(self, q, seq, batch, device, dtype):
        key = (q, seq, batch, device, dtype)
        if key in self.cache:
            return self.cache[key]
        rows = round(np.sqrt(q * 9 / 16))
        width = q // rows
        if rows * width != q or batch != 2 * len(self.masks):
            raise ValueError("Unexpected SDXL attention geometry or CFG batch")
        n = len(self.masks)
        prior = np.zeros((batch, q, seq), np.float32)
        for i, masks in enumerate(self.masks):
            for region, columns in self.columns.items():
                loc = cv2.resize(masks[region], (width, rows), interpolation=cv2.INTER_AREA).reshape(-1)
                field = self.strength * (loc - loc.mean())
                prior[n + i][:, columns] = field[:, None]
        self.cache[key] = torch.from_numpy(prior).to(device, dtype)
        self.sizes.add((width, rows))
        return self.cache[key]


class RegionalProcessor:
    def __init__(self, base, layout):
        self.base, self.layout = base, layout

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        if self.layout.active and encoder_hidden_states is not None:
            batch, q, _ = hidden_states.shape
            bias = self.layout.bias(
                q, encoder_hidden_states.shape[1], batch, hidden_states.device, hidden_states.dtype
            )
            attention_mask = bias if attention_mask is None else attention_mask + bias
            self.layout.calls += 1
        return self.base(
            attn,
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            temb=temb,
        )
