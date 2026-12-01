"""Render the markdown docs in this repository to styled, self-contained HTML.

    python blog/render_essay.py                  # all four documents
    python blog/render_essay.py essay pipeline   # only these
    python blog/render_essay.py --out-dir site essay

Needs the `markdown` package.
"""
import argparse
import re
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
DOCS = {
    "essay": (HERE / "essay_elementary_condensation.md",
              "Elementary Condensation — draft", "essay.html"),
    "pipeline": (HERE.parent / "docs" / "pipeline_walkthrough.md",
                 "Condensation pipeline walkthrough", "pipeline.html"),
    "blog_wp": (HERE / "blog_work_package.md",
                "Blog post work package", "blog_wp.html"),
    "schematics": (HERE / "blog_schematics.md",
                   "Blog schematics spec", "schematics_spec.html"),
}

CSS = """
  body { font-family: Georgia, 'Times New Roman', serif; max-width: 720px;
         margin: 2.5em auto 5em; padding: 0 1.5em; color: #222;
         line-height: 1.7; font-size: 18px; }
  h1 { font-size: 1.7em; margin-bottom: 0.2em; }
  h2 { font-size: 1.25em; margin-top: 2.4em; }
  hr { border: none; border-top: 1px solid #ddd; margin: 2em 0; }
  a { color: #06c; }
  blockquote, .fig {
    background: #faf8f2; border-left: 3px solid #d4b85a; padding: 0.6em 1em;
    margin: 1.2em 0; font-style: italic; color: #555; font-size: 0.92em; }
  .footnote { font-size: 0.85em; color: #555; border-top: 1px solid #ddd;
              margin-top: 3em; padding-top: 1em; }
  .footnote hr { display:none; }
  .footnote ol { padding-left: 1.5em; }
  .footnote li { margin-bottom: 0.8em; }
  sup { font-size: 0.7em; }
  em { color: #333; }
  .draft { font-family: -apple-system, sans-serif; font-size: 13px;
           color: #999; }
  table { border-collapse: collapse; font: 14px -apple-system, sans-serif;
          margin: 1em 0; width: 100%; }
  th, td { padding: 6px 10px; text-align: left; border: 1px solid #ddd;
           vertical-align: top; }
  th { background: #f0f0f0; }
  td:first-child { width: 32%; }
  code { background: #eee; padding: 1px 5px; border-radius: 3px;
         font-size: 0.92em; }
"""


def render(src, title, out_name, out_dir):
    raw = open(src, encoding="utf-8").read()
    raw = re.sub(r"^\*\[figure: (.+?)\]\*$",
                 r'<p class="fig">[figure: \1]</p>', raw, flags=re.M)
    raw = re.sub(r"^\*(Draft .+?|Every step .+?)\*$",
                 r'<p class="draft">\1</p>', raw, flags=re.M)
    body = markdown.markdown(raw, extensions=["footnotes", "md_in_html",
                                              "tables"])
    html = (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{title}</title><style>{CSS}</style></head>"
            f"<body>{body}</body></html>")
    out = Path(out_dir) / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {out}  ({len(html)} bytes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("docs", nargs="*", metavar="doc", help=f"which documents (default: all): {', '.join(DOCS)}")
    ap.add_argument("--out-dir", default=".", help="where to write the HTML files")
    args = ap.parse_args()
    unknown = [k for k in args.docs if k not in DOCS]
    if unknown:
        ap.error(f"unknown document(s): {', '.join(unknown)}")
    for k in args.docs or list(DOCS):
        render(*DOCS[k], args.out_dir)
