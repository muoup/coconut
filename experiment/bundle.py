from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def bundle(path):
    root = Path(__file__).resolve().parents[1]
    sources = [root / name for name in ("train.py", "evaluate.py", "infer.py", "requirements.txt")]
    for package in ("tasks", "model", "reasoning", "training", "evaluation", "experiment", "experiments", "tests"):
        sources.extend(sorted((root / package).glob("*.py")))
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for source in sources:
            archive.write(source, source.relative_to(root))


if __name__ == "__main__":
    output = Path(".local/coconut-source.zip")
    bundle(output)
    print(output)
