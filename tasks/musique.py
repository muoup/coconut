import json
import re
import string
from dataclasses import dataclass
from random import Random

from huggingface_hub import hf_hub_download

from tasks.task import Example, Step


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def rows(split, revision, rng):
    path = hf_hub_download("dgslibisey/MuSiQue", f"musique_ans_v1.0_{split}.jsonl",
                           repo_type="dataset", revision=revision)
    with open(path, "rb") as stream:
        lines = stream.readlines()
    rng.shuffle(lines)
    for line in lines:
        yield json.loads(line)


@dataclass(frozen=True)
class MuSiQue:
    revision: str = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
    max_prompt: int = 320
    max_bridge: int = 12
    distractors: int = 0
    full_trace: bool = False

    def examples(self, split, seed, encoder, limit):
        rng = Random(seed)
        for row in rows(split, self.revision, rng):
            hops = row["question_decomposition"]
            if not row["answerable"] or len(hops) != 2 or "#1" not in hops[1]["question"]:
                continue
            bridge = hops[0]["answer"].strip()
            answer = row["answer"].strip()
            aliases = row["answer_aliases"]
            acceptable = {normalize(a) for a in [answer, *aliases]}
            if not normalize(answer) or not normalize(bridge) or normalize(bridge) in acceptable:
                continue
            supports = [p for p in row["paragraphs"] if p["is_supporting"]]
            if len(supports) != 2:
                continue
            if self.distractors:
                other = [p for p in row["paragraphs"] if not p["is_supporting"]]
                if len(other) < self.distractors:
                    continue
                supports.extend(rng.sample(other, self.distractors))
            rng.shuffle(supports)
            context = "\n\n".join(p["title"] + "\n" + p["paragraph_text"] for p in supports)
            prompt = f"{context}\n\nGive only the short answer to this question.\n{row['question']}"
            step = Step(" " + bridge, bridge)
            steps = (step,)
            if self.full_trace:
                first = hops[0]["question"].strip()
                second = hops[1]["question"].strip().replace("#1", bridge)
                if not first or not second:
                    continue
                steps = (Step(" " + first), step, Step(" " + second))
                if len(encoder.tokens("".join(s.text for s in steps))) > 128:
                    continue
            metadata = dict(key=row["question"].casefold().strip(), id=row["id"], aliases=aliases)
            example = Example(prompt, answer, steps, metadata)
            if len(encoder.answer(example)) > limit or len(encoder.tokens(step.text)) > self.max_bridge:
                continue
            if len(encoder.prompt(prompt)) <= self.max_prompt:
                yield example

    def score(self, example, answer):
        prediction = normalize(answer)
        aliases = [example.answer, *example.metadata["aliases"]]
        return dict(correct=bool(prediction) and prediction in {normalize(a) for a in aliases},
                    invalid=not prediction)
