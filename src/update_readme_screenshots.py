
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
README = BASE_DIR / "README.md"
SCREENSHOTS = BASE_DIR / "screenshots" / "v2"

images = sorted(SCREENSHOTS.glob("*.png"))

if not images:
    raise SystemExit("No screenshots found.")

content = README.read_text(encoding="utf-8")

section = [
    "## 📸 Dashboard Screenshots",
    "",
    "Air Quality Intelligence System V2.0",
    ""
]

for image in images:

    title = image.stem.split("_", 1)[-1]
    title = title.replace("_", " ").title()

    relative_path = image.relative_to(BASE_DIR).as_posix()

    section.extend([
        f"### {title}",
        "",
        f"![{title}]({relative_path})",
        "",
        "---",
        ""
    ])

start = content.find("## 📸 Dashboard Screenshots")

if start != -1:
    end = content.find("\n## ", start + 3)

    if end == -1:
        end = len(content)

    content = (
        content[:start]
        + "\n".join(section)
        + "\n"
        + content[end:]
    )

else:
    content += "\n\n" + "\n".join(section)

README.write_text(content, encoding="utf-8")

print("=" * 55)
print("README UPDATED SUCCESSFULLY")
print(f"Screenshots Added: {len(images)}")
print("=" * 55)
