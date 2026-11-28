"""Measure landmarks independently of the map prior and gate new fusion observations."""

from dataclasses import asdict, dataclass
import json

import cv2
import numpy as np

from .evaluation import box_iou
from ..bundle import digest


@dataclass(frozen=True)
class LandmarkRule:
    id: str
    query: str
    required: bool


@dataclass(frozen=True)
class Detection:
    box: tuple
    score: float
    class_cosine: float | None = None
    class_margin: float | None = None


class CropClassifier:
    BACKGROUND = ("a paved walkway or empty plaza", "a building, roof or pavilion",
                  "trees, a garden, or outdoor scenery", "a fountain or swimming pool")

    def __init__(self, checkpoint, captions, backgrounds=None):
        self.checkpoint = checkpoint
        self.captions = captions
        self.backgrounds = self.BACKGROUND if backgrounds is None else tuple(backgrounds)
        self.processor = self.model = None

    def __call__(self, image, proposals, queries):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if self.model is None:
            self.processor = CLIPProcessor.from_pretrained(self.checkpoint, local_files_only=True)
            self.model = CLIPModel.from_pretrained(self.checkpoint, local_files_only=True).eval()
        crops = []
        extent = np.array([image.width, image.height] * 2)
        for item in proposals:
            x0, y0, x1, y1 = (np.asarray(item.box) * extent).round().astype(int)
            crops.append(image.crop((x0, y0, x1, y1)))
        classes = [self.captions[query] for query in queries] + list(self.backgrounds)
        inputs = self.processor(text=["A photo of " + label for label in classes], images=crops,
                                padding=True, return_tensors="pt")
        with torch.inference_mode():
            scores = (self.model(**inputs).logits_per_image / self.model.logit_scale.exp()).cpu().numpy()
        detections = {query: [] for query in queries}
        for item, row in zip(proposals, scores, strict=True):
            winner, other = np.argsort(-row)[:2]
            margin = float(row[winner] - row[other])
            if winner < len(queries) and margin >= .008:
                detections[queries[winner]].append(Detection(item.box, item.score, float(row[winner]), margin))
        return detections


class GroundingDinoDetector:
    def __init__(self, checkpoint, *, joint_labels=False, classifier=None):
        self.checkpoint = checkpoint
        self.joint_labels = joint_labels
        self.classifier = classifier
        self.processor = self.model = None

    def detect(self, rgb, queries, minimum_score):
        import torch
        from PIL import Image
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        if self.model is None:
            self.processor = AutoProcessor.from_pretrained(self.checkpoint, local_files_only=True)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.checkpoint, local_files_only=True, use_safetensors=True,
            ).eval()
        image = Image.fromarray(rgb)
        height, width = rgb.shape[:2]
        extent = np.array([width, height, width, height])
        if self.joint_labels:
            return self.detect_joint(image, queries, minimum_score)
        detections = {}
        # Each query sees the entire image and only the object name.
        for query in queries:
            inputs = self.processor(images=image, text=query + ".", return_tensors="pt",
                                    size={"shortest_edge": 640, "longest_edge": 1024})
            with torch.inference_mode():
                output = self.model(**inputs)
            result = self.processor.post_process_grounded_object_detection(
                output, inputs.input_ids, threshold=minimum_score, text_threshold=.20,
                target_sizes=[(height, width)],
            )[0]
            candidates = []
            for raw, score in zip(result["boxes"].cpu().numpy(), result["scores"].cpu().tolist(), strict=True):
                box = np.clip(raw / extent, 0, 1)
                if np.isfinite(box).all() and np.isfinite(score) and box[2] > box[0] and box[3] > box[1]:
                    candidates.append(Detection(tuple(box.tolist()), score))
            kept = []
            for candidate in sorted(candidates, key=lambda item: -item.score):
                if all(box_iou(candidate.box, old.box) < .5 for old in kept):
                    kept.append(candidate)
            detections[query] = kept
        return detections

    def detect_joint(self, image, queries, minimum_score):
        import torch

        phrases = (*queries, "amusement park ride") if self.classifier is not None and len(queries) > 1 else queries
        inputs = self.processor(images=image, text=". ".join(phrases) + ".", return_tensors="pt",
                                size={"shortest_edge": 640, "longest_edge": 1024})
        sequence = inputs.input_ids[0].tolist()
        tokenizer = self.processor.tokenizer
        spans = []
        start = 0
        for query in phrases:
            tokens = tokenizer(query, add_special_tokens=False).input_ids
            stop = len(sequence) - len(tokens) + 1
            start = next(i for i in range(start, stop) if sequence[i:i + len(tokens)] == tokens)
            spans.append(slice(start, start + len(tokens)))
            start += len(tokens)
        with torch.inference_mode():
            output = self.model(**inputs)
            probabilities = output.logits[0].sigmoid().cpu().numpy()
            centers, sizes = np.split(output.pred_boxes[0].cpu().numpy(), 2, axis=-1)
        boxes = np.concatenate((centers - sizes / 2, centers + sizes / 2), axis=-1).clip(0, 1)
        pixels = (boxes[:, 2:] - boxes[:, :2]) * np.array([image.width, image.height])
        scores = np.stack([probabilities[:, span].mean(axis=1) for span in spans], axis=-1)
        selected = {query: [] for query in queries}
        kept = []
        # All labels compete using image evidence before any map comparison.
        for index in np.argsort(-scores.max(axis=1), kind="stable"):
            label = int(scores[index].argmax())
            score, box = float(scores[index, label]), boxes[index]
            if score < minimum_score or not np.isfinite(box).all() or (pixels[index] < 4).any():
                continue
            if all(box_iou(box, previous.box) < .55 for previous in kept):
                detection = Detection(tuple(box.tolist()), score)
                if self.classifier is None:
                    selected[queries[label]].append(detection)
                kept.append(detection)
                if self.classifier is not None and len(kept) == 16:
                    break
        if self.classifier is not None and kept:
            return self.classifier(image, kept, queries)
        return selected


@dataclass(frozen=True)
class LandmarkVerifier:
    detector: object
    rules: tuple
    minimum_score: float
    minimum_iou: float
    maximum_center_displacement: float
    minimum_box_fraction: float
    minimum_box_side_fraction: float = 0.
    unexpected_score: float = .25

    @classmethod
    def from_plan(cls, path, layout, checkpoint, *, classifier_checkpoint=None):
        plan = json.loads(path.read_text())
        if checkpoint is None:
            if "landmark_verification" in plan:
                raise ValueError("A plan with landmark_verification requires --landmark-detector.")
            return None
        data = plan.get("landmark_verification")
        if not isinstance(data, dict) or not isinstance(data.get("landmarks"), list):
            raise ValueError("A detector requires landmark_verification.landmarks in the map plan.")
        rules = []
        captions = {}
        for row in data["landmarks"]:
            query = row["query"].strip().lower()
            required = row.get("required", True)
            if not query or "." in query or type(required) is not bool:
                raise ValueError("Expected a landmark name query and a boolean required flag.")
            rules.append(LandmarkRule(row["id"], query, required))
            captions[query] = row.get("classification_prompt", f"a {query}")
        ids = {rule.id for rule in rules}
        if (not any(rule.required for rule in rules) or len(ids) != len(rules)
                or ids - {item.id for item in layout.landmarks}):
            raise ValueError("Verification needs unique map landmark IDs and at least one required landmark.")
        values = [float(data.get(name, default)) for name, default in (
            ("minimum_score", .25), ("minimum_iou", .30), ("maximum_center_displacement", .45),
            ("minimum_box_fraction", .003),
        )]
        if not all(0 < value <= 1 for value in values):
            raise ValueError("Landmark thresholds must be finite values in (0, 1].")
        minimum_side = float(data.get("minimum_box_side_fraction", 0.))
        unexpected_score = float(data.get("unexpected_score", values[0]))
        if not 0 <= minimum_side <= 1 or not values[0] <= unexpected_score <= 1:
            raise ValueError("Invalid minimum box side or unexpected-object confidence.")
        joint_labels = data.get("joint_labels", False)
        if type(joint_labels) is not bool:
            raise ValueError("joint_labels must be a boolean.")
        if data.get("classify_proposals") and (classifier_checkpoint is None or not joint_labels):
            raise ValueError("This plan requires joint_labels and --landmark-classifier.")
        if classifier_checkpoint is not None and not joint_labels:
            raise ValueError("The crop classifier requires joint landmark proposals.")
        backgrounds = data.get("classification_backgrounds")
        if backgrounds is not None and (not isinstance(backgrounds, list) or not backgrounds
                                        or not all(isinstance(label, str) and label.strip() for label in backgrounds)):
            raise ValueError("classification_backgrounds must be a nonempty list of captions.")
        classifier = CropClassifier(classifier_checkpoint, captions, backgrounds) if classifier_checkpoint is not None else None
        detector = GroundingDinoDetector(checkpoint, joint_labels=joint_labels, classifier=classifier)
        return cls(detector, tuple(rules), *values, minimum_side, unexpected_score)

    def record(self):
        classifier = self.detector.classifier
        details = {"detector": "Grounding DINO", "weights_sha256": digest(self.detector.checkpoint / "model.safetensors"),
                   "joint_labels": self.detector.joint_labels,
                   "landmarks": [asdict(rule) for rule in self.rules], "minimum_score": self.minimum_score,
                   "minimum_iou": self.minimum_iou, "maximum_center_displacement": self.maximum_center_displacement,
                   "minimum_box_fraction": self.minimum_box_fraction,
                   "minimum_box_side_fraction": self.minimum_box_side_fraction, "unexpected_score": self.unexpected_score}
        if classifier is not None:
            weights = classifier.checkpoint / "model.safetensors"
            if not weights.is_file():
                weights = classifier.checkpoint / "pytorch_model.bin"
            details["crop_classifier"] = {"model": "CLIP", "weights_sha256": digest(weights),
                                          "captions": classifier.captions, "backgrounds": classifier.backgrounds,
                                          "minimum_cosine_margin": .008}
        return details

    def check(self, rgb, projected):
        expected = {entry.id: entry.box for entry in projected.grounding}
        queries = tuple(dict.fromkeys(rule.query for rule in self.rules))
        detected = self.detector.detect(rgb, queries, self.minimum_score)
        detected = {query: [item for item in detected[query] if item.score >= self.minimum_score]
                    for query in queries}
        height, width = rgb.shape[:2]
        extent = np.array([width, height], np.float64)
        used = set()
        rows = {}
        # Match visible instances first if a map has multiple landmarks with the same name.
        for rule in sorted(self.rules, key=lambda item: item.id not in expected):
            candidates = detected[rule.query]
            box = expected.get(rule.id)
            measurable = False
            if box is not None:
                sides = (box[2] - box[0], box[3] - box[1])
                measurable = min(sides) >= self.minimum_box_side_fraction and sides[0] * sides[1] >= self.minimum_box_fraction
            row = {"query": rule.query, "required": rule.required, "expected_box": box,
                   "detections": [asdict(item) for item in candidates], "detected_box": None, "score": None,
                   "iou": None, "center_error_px": None, "center_displacement": None}
            available = [(i, d) for i, d in enumerate(candidates) if (rule.query, i) not in used]
            if not measurable:
                unexpected = [item for _, item in available if item.score >= self.unexpected_score]
                row["status"] = "not_evaluable" if box is not None else ("unexpected" if unexpected else "not_visible")
                if row["status"] == "unexpected":
                    strongest = max(unexpected, key=lambda item: item.score)
                    row.update(detected_box=strongest.box, score=strongest.score)
            elif not available:
                row.update(status="missing", iou=0.)
            else:
                if sum(r.query == rule.query for r in self.rules) > 1:
                    index, item = max(available, key=lambda pair: (box_iou(pair[1].box, box), pair[1].score))
                else:
                    # For a single landmark of this type, use the strongest independent detection.
                    index, item = max(available, key=lambda pair: pair[1].score)
                used.add((rule.query, index))
                target = np.asarray(box).reshape(2, 2)
                found = np.asarray(item.box).reshape(2, 2)
                delta = found.mean(axis=0) - target.mean(axis=0)
                distance = float(np.linalg.norm(delta * extent))
                displacement = float(np.max(abs(delta) / (target[1] - target[0])))
                iou = box_iou(box, item.box)
                passed = iou >= self.minimum_iou and displacement <= self.maximum_center_displacement
                row.update(status="passed" if passed else "misaligned", detected_box=item.box, score=item.score,
                           iou=iou, center_error_px=distance, center_displacement=displacement,
                           class_cosine=item.class_cosine, class_margin=item.class_margin)
            rows[rule.id] = row
        failures = [name for name, row in rows.items() if row["required"] and row["status"] in {"missing", "misaligned", "unexpected"}]
        checked = [row for row in rows.values() if row["iou"] is not None]
        supported = any(row["required"] and row["status"] == "passed" for row in rows.values())
        return {"status": "failed" if failures else ("passed" if supported else "not_applicable"),
                "failures": failures, "landmarks": rows,
                "mean_iou": float(np.mean([row["iou"] for row in checked])) if checked else None,
                "recall_iou50": sum(row["iou"] >= .5 for row in checked) / len(checked) if checked else None}


def detection_overlay(rgb, report):
    image = rgb.copy()
    height, width = rgb.shape[:2]
    extent = np.array([width, height, width, height])
    for name, row in report["landmarks"].items():
        for field, color, label in (("expected_box", (251, 210, 89), "map"),
                                    ("detected_box", (69, 220, 247), "detected")):
            if row[field] is None:
                continue
            x0, y0, x1, y1 = np.rint(np.asarray(row[field]) * extent).astype(int)
            cv2.rectangle(image, (x0, y0), (max(0, x1-1), max(0, y1-1)), color, 2, cv2.LINE_AA)
            cv2.putText(image, f"{name} {label}", (x0+2, min(height-5, max(17, y0+16))),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
    return image
