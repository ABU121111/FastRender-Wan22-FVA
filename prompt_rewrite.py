"""Build and load FastRender's text-only index for existing Magpie shards."""

import argparse
import json
import re
import tarfile
import tempfile
from pathlib import Path

import torch.nn.functional as F

from proxy_types import PROXY_TYPES, validate_proxy_type
from solar_pairs import paired_entries


SCHEMA = "fastrender-magpie-prompts-v1"

SECTIONS = re.compile(
    r"^[ \t]*(subject[ _]+definitions|summary|retention[ _]+analysis|"
    r"detailed[ _]+description|integrated[ _]+multimodal[ _]+description|"
    r"(?:overall[ _]+)?soundscape|(?:non[ _]+diegetic[ _]+)?music)\s*[:.][ \t]*",
    re.IGNORECASE | re.MULTILINE,
)
REFERENCES = re.compile(r"[<\[]\s*(?:video|image|picture)\s+(\d+)\s*[>\]]", re.IGNORECASE)
TASK_PREFIX = re.compile(
    r"^\[(?:keyframe completion(?:\s*\+\s*reference generation)?|reference generation|reference guided)\]\s*",
    re.IGNORECASE,
)
TARGET_TEMPLATE = re.compile(
    r"\bThe (?:target video|shot) (?:begins from (?:the RGB first frame|the proxy video)"
    r"(?: and follows the frame-by-frame structure and motion of the proxy video)?"
    r"|follows the frame-by-frame structure and motion of the proxy video)\.\s*",
    re.IGNORECASE,
)
ROLE_GUIDANCE = (
    "Follow the proxy video's layout, geometry, subject motion, and camera path. "
    "Continue from the RGB first frame and preserve the subjects' identity and initial appearance."
)
ROLE_MAP = {
    "structure + first frame + text": ("the proxy video", "the RGB first frame"),
    "structure + text": ("the proxy video",),
    "first frame + text": ("the RGB first frame",),
    "text only": (),
}
VISUAL_SECTIONS = {"summary", "detailed_description", "integrated_multimodal_description"}


def format_proxy_prompt(prompt, proxy_type=None):
    if proxy_type is None:
        return prompt
    label, instruction = PROXY_TYPES[validate_proxy_type(proxy_type)]
    # Rewritten Magpie prompts already carry generic guidance about full geometry.
    description = prompt.removeprefix(ROLE_GUIDANCE).lstrip()
    return f"Reference modality: {label} video. {instruction} {description}".rstrip()


def rewrite_prompt(raw, training_input):
    roles = ROLE_MAP.get(training_input, ())

    def describe_reference(match):
        number = int(match[1])
        if not 1 <= number <= len(roles):
            raise ValueError(f"Unmapped {match[0]} for source input {training_input!r}")
        return roles[number - 1]

    fields = list(SECTIONS.finditer(raw))
    sections = [("body", raw[:fields[0].start()] if fields else raw)]
    for i, field in enumerate(fields):
        end = fields[i + 1].start() if i + 1 < len(fields) else len(raw)
        label = re.sub(r"[ _]+", "_", field[1].lower())
        if label in VISUAL_SECTIONS:
            sections.append((label, raw[field.end():end]))

    visual = []
    for label, section in sections:
        text = TASK_PREFIX.sub("", " ".join(section.split()))
        text = TARGET_TEMPLATE.sub("", REFERENCES.sub(describe_reference, text))
        if text:
            visual.append((label, text.strip()))

    # Preserve the full visual description and remove only exact repeated summary sentences.
    def sentences(text):
        return re.split(r"(?<=[.!?])\s+", text)

    detail_sentences = {
        sentence.casefold() for label, text in visual if label != "summary" for sentence in sentences(text)
    }
    parts = [
        " ".join(sentence for sentence in sentences(text) if sentence.casefold() not in detail_sentences)
        if label == "summary" else text
        for label, text in visual
    ]
    description = " ".join(part for part in parts if part)
    if not description:
        raise ValueError("No visual description remains after rewriting")
    return f"{ROLE_GUIDANCE} {description}"


def tokenize_prompt_batch(tokenizer, prompts, padding_floor=0):
    ids, mask = tokenizer(
        list(prompts), return_mask=True, add_special_tokens=True,
        padding="longest", truncation=False, max_length=None, verbose=False,
    )
    # Wan DiT does not receive the text mask. A shared padding floor keeps the
    # number of padding positions stable for all prompts covered by the index.
    padding = padding_floor - ids.shape[1]
    if padding > 0:
        ids = F.pad(ids, (0, padding), value=tokenizer.tokenizer.pad_token_id)
        mask = F.pad(mask, (0, padding))
    return ids, mask


def read_prompt_index(path, *, header_only=False):
    with Path(path).open(encoding="utf-8") as file:
        header = json.loads(file.readline())
        if header.get("schema") != SCHEMA or header["rewritten"]["max_tokens"] < 1:
            raise ValueError(f"Invalid FastRender prompt index: {path}")
        if header_only:
            return header
        prompts = {}
        for line in file:
            row = json.loads(line)
            if row["id"] in prompts or not row["prompt"]:
                raise ValueError(f"Duplicate ID or empty prompt in {path}: {row['id']}")
            prompts[row["id"]] = row["prompt"]
    if len(prompts) != header["count"]:
        raise ValueError(f"Prompt index row count mismatch: {path}")
    return prompts


def token_stats(lengths):
    return {
        "mean_tokens": round(sum(lengths) / len(lengths), 2),
        "max_tokens": max(lengths),
        "over_512": sum(length > 512 for length in lengths),
    }


def build_prompt_index(cfg):
    from diffsynth.models.wan_video_text_encoder import HuggingfaceTokenizer

    tokenizer = HuggingfaceTokenizer(str(Path(cfg["model_dir"]) / "google" / "umt5-xxl"), clean="whitespace")
    root = Path(cfg["dataset_dir"])
    shards = json.loads(Path(cfg["selected_shards"]).read_text(encoding="utf-8"))
    rows = {}
    original_lengths = []
    rewritten_lengths = []

    def lengths(prompts):
        _, mask = tokenize_prompt_batch(tokenizer, prompts)
        return mask.sum(dim=1).tolist()

    for number, name in enumerate(shards, 1):
        originals, rewritten, keys = [], [], []
        with tarfile.open(root / name, "r:") as archive:
            members = {member.name: member for member in archive if member.isfile()}
            for key, entry in paired_entries(members):
                with archive.extractfile(entry) as source:
                    metadata = json.load(source)
                try:
                    prompt = rewrite_prompt(metadata["prompt"], metadata.get("training_input"))
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"Could not rewrite {name}/{key}: {error}") from error
                if key in rows or key in keys:
                    raise ValueError(f"Duplicate original video ID: {name}/{key}")
                keys.append(key)
                originals.append(metadata["prompt"])
                rewritten.append(prompt)
        if keys:
            original_lengths.extend(lengths(originals))
            counts = lengths(rewritten)
            rewritten_lengths.extend(counts)
            rows.update((key, (prompt, count)) for key, prompt, count in zip(keys, rewritten, counts, strict=True))
        if number % 30 == 0 or number == len(shards):
            print(f"Shards {number}/{len(shards)}, prompts {len(rows):,}", flush=True)

    if not rows or len(rows) != cfg.get("expected_pairs", len(rows)):
        raise ValueError(f"Expected {cfg.get('expected_pairs')} original pairs, rewrote {len(rows)}")
    header = {
        "schema": SCHEMA, "count": len(rows),
        "original": token_stats(original_lengths), "rewritten": token_stats(rewritten_lengths),
    }

    path = Path(cfg["prompt_index"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(header) + "\n")
            for key, (prompt, count) in rows.items():
                file.write(json.dumps({"id": key, "prompt": prompt, "tokens": count}, ensure_ascii=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

    print(json.dumps(header, indent=2))
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="A config with an explicit prompt_index path")
    args = parser.parse_args()
    build_prompt_index(json.loads(Path(args.config).read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
