import json
import re
from dataclasses import dataclass
from random import Random

from huggingface_hub import hf_hub_download

from tasks.task import Example, Step


def normalize(text):
    return " ".join(text.casefold().split()).rstrip(".")


def hint(trace, answer):
    body, marker, final = trace.partition("Final answer:")
    if not marker or not final.strip():
        return ""
    sentences = re.split(r"(?<=[.?!])\s+|\n+", body.strip())
    values = "|".join(re.escape(normalize(value)) for value in (answer, final))
    pattern = re.compile(r"(?<!\w)(?:" + values + r")(?!\w)", re.IGNORECASE)
    prefix = ""
    for sentence in sentences[:-1]:
        candidate = " ".join(f"{prefix} {sentence}".split())
        if pattern.search(candidate):
            break
        prefix = candidate
    return prefix


def reasoning_steps(trace, answer):
    body, marker, final = trace.partition("Final answer:")
    if not marker or not final.strip():
        return ()
    body = re.sub(r"^[ \t]*(?:[-*]|\d+[.)])[ \t]+", "", body, flags=re.MULTILINE)
    parts = re.split(r"\n+|(?<=[.!?;:])[ \t]+|(?<=,)[ \t]+(?=(?:so|then|and|but|which|leaving|giving)\b)",
                     body.strip(), flags=re.IGNORECASE)
    steps = [Step(" " + part.strip()) for part in parts if part.strip()]
    if steps and normalize(steps[-1].text) in {normalize(answer), normalize(final)}:
        steps.pop()
    return tuple(steps) if len(steps) >= 2 else ()


@dataclass(frozen=True)
class OpenThink:
    revision: str = "6044a123d8cde6a0f484595bfdbc17c4e666c792"
    max_prompt: int = 256
    max_hint: int = 128
    full_trace: bool = False

    def pool(self, seed, encoder, limit):
        path = hf_hub_download("slmconsortium/OpenThink", "data/openthink.jsonl",
                               repo_type="dataset", revision=self.revision)
        with open(path, "rb") as stream:
            lines = stream.readlines()
        Random(seed).shuffle(lines)
        for line in lines:
            row = json.loads(line)
            question = row["question"].strip()
            answer = row["answer"].strip()
            if not row["agree"] or not normalize(answer):
                continue
            if self.full_trace:
                steps = reasoning_steps(row["trace"], answer)
            else:
                trace = hint(row["trace"], answer)
                steps = (Step(" " + trace),) if trace else ()
            if not steps or not 4 <= len(encoder.tokens("".join(s.text for s in steps))) <= self.max_hint:
                continue
            prompt = f"{question}\nGive only the short final answer."
            metadata = dict(key=normalize(question), category=row["category"], subtopic=row["subtopic"])
            example = Example(prompt, answer, steps, metadata)
            if len(encoder.answer(example)) <= limit and len(encoder.prompt(prompt)) <= self.max_prompt:
                yield example

    def score(self, example, answer):
        prediction = normalize(answer)
        return dict(correct=prediction == normalize(example.answer), invalid=not prediction)
