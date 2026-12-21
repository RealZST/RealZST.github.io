#!/usr/bin/env python3
"""Combine the logic-chain note and its chapters into one PDF, in Chinese or English.

    bundle exec jekyll serve --no-watch -d <site dir>      # in another terminal
    python3 scripts/build-book.py <site dir> <out.pdf> [zh|en] [http://127.0.0.1:4000]

Reads the rendered pages from <site dir>, writes <site dir>/book.html and prints
it with headless Chrome. Two passes: the first finds the page of every heading,
the second prints the contents with page numbers. Needs pdftotext (poppler).
"""
import datetime, html, pathlib, re, subprocess, sys

CHAPTERS = ["logic-chain", "lc-background", "lc-single-gpu", "lc-data-parallel", "lc-model-parallel",
            "lc-moe", "lc-inference", "lc-serving", "lc-rl"]
PUBLIC = "https://realzst.github.io"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
TEXT = {
    "zh": dict(path="zh/", label="第 {} 章", sep="　", title="LLM Infra 逻辑链", main="总览：三堵墙与瓶颈转移", sub="训练与推理系统：主线与分章",
               draft="审阅稿", toc="目录"),
    "en": dict(path="", label="Chapter {}", sep="  ", title="The Logic Chain of LLM Infra", main="Overview: Three Walls and the Bottleneck Shift",
               sub="Training and inference systems: the main line and its chapters", draft="Review draft", toc="Contents"),
}

CSS = """
@page { size: A4; margin: 16mm 14mm 17mm;
  @bottom-center { content: counter(page); font: 9pt 'Inter', sans-serif; color: #8a8074; } }
@page cover { @bottom-center { content: none; } }
html, body { background: #fff !important; margin: 0; padding: 0; }
body { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.book { zoom: .74; }
.cover { page: cover; break-after: page; padding-top: 300px; text-align: center; }
.cover h1 { font-size: 46px; margin: 0 0 18px; }
.cover p { color: var(--color-muted); font-size: 18px; margin: 8px 0; }
.toc { break-after: page; }
.toc h1, .chapter > h1 { font-size: 32px; line-height: 1.35; margin: 0 0 22px; }
.toc a { display: flex; align-items: baseline; gap: 8px; color: inherit !important; text-decoration: none !important; border: 0 !important; background: none !important; }
.toc a i { flex: 1; border-bottom: 1px dotted #cbbfa8; }
.toc a span:last-child { font-variant-numeric: tabular-nums; min-width: 2em; text-align: right; }
.toc .c { font-weight: 600; font-size: 15.5px; margin: 10px 0 2px; break-after: avoid; }
.toc .s { font-size: 13px; line-height: 1.5; padding-left: 1.6em; color: var(--color-muted); }
.chapter { break-before: page; }
.chapter > .no { color: var(--color-primary); font-weight: 600; font-size: 15px; margin: 0 0 6px; }
.note-body, .note-page.note-wide { max-width: none !important; }
.note-body h2, .note-body h3, .bc-sh, .bc-hd, .bc-sl, .bc-goal, thead { break-after: avoid; }
.note-body li, .note-body tr, .bc-r, .bc-walls, .bc-key, .bc-nx, .lc-formula, figure { break-inside: avoid; }
.bc-seg { break-inside: avoid; }
.note-body table { display: table !important; font-size: 14px !important; }
.note-body figure.fig { break-inside: avoid; }
.note-body .bc-hd, .note-body .bc-r { grid-template-columns: 114px 250px 225px 1fr; }
.note-body p { orphans: 2; widows: 2; }
.note-body .bc-r { color: inherit !important; text-decoration: none !important; }
/* The chapters follow one another in the book: no row pointing to the next chapter. */
.note-body .bc-r.nx.out { display: none; }
.mark { position: absolute; font-size: 2px; line-height: 1; color: #fff; white-space: nowrap; }
"""


def chapter(site, slug, number, lang):
    t = TEXT[lang]
    page = (site / "notes" / slug / t["path"] / "index.html").read_text()
    title = html.unescape(re.search(r'<h1 class="note-header">(.*?)</h1>', page, re.S).group(1)).strip()
    if number == 0:                                   # the cover carries the book's title; chapter 0 has its own
        title = t["main"]
    body = re.search(r'<article class="note-body">(.*?)</article>', page, re.S).group(1)

    def link(m):
        target, anchor = m.group(1), m.group(2)
        if target in CHAPTERS:
            return f'href="#{target}{"--" + anchor if anchor else ""}"'
        return f'href="{PUBLIC}/notes/{target}/{t["path"]}{"#" + anchor if anchor else ""}"'

    body = re.sub(r'\bid="([^"]+)"', rf'id="{slug}--\1"', body)
    body = re.sub(r'url\(#([^)]+)\)', rf'url(#{slug}--\1)', body)
    body = re.sub(r'href="#([^"]+)"', rf'href="#{slug}--\1"', body)
    body = re.sub(r'href="/notes/([^/"#]+)/' + t["path"] + r'(?:#([^"]+))?"', link, body)
    # Links leave the book for the public site; images load from the local build.
    body = re.sub(r'href="/(?!/)', f'href="{PUBLIC}/', body)
    heads = [(f"{slug}--{i}", re.sub(r"<[^>]+>", "", t).strip())
             for i, t in re.findall(r'<section class="bc-st[^"]*" id="' + slug + r'--([^"]+)">.*?<h3>(.*?)</h3>', body, re.S)]
    label = t["label"].format(number)
    return dict(slug=slug, label=label, title=title, body=body, heads=heads)


def render(chapters, pages, widows_js, marks, lang):
    t = TEXT[lang]
    keys = [k for c in chapters for k in [c["slug"], *[h[0] for h in c["heads"]]]]
    def mark(key): return f'<span class="mark">@@{keys.index(key)}@@</span>' if marks else ""
    def row(cls, key, text):
        return f'<div class="{cls}"><a href="#{key}"><span>{text}</span><i></i><span>{pages.get(key, 999)}</span></a></div>'
    toc = "".join(row("c", c["slug"], f'{c["label"]}{t["sep"]}{c["title"]}') + "".join(row("s", k, t) for k, t in c["heads"])
                  for c in chapters)
    parts = []
    for c in chapters:
        body = c["body"]
        for key, _ in c["heads"]:
            body = re.sub(rf'(<section class="bc-st[^"]*" id="{re.escape(key)}">.*?<h3>)', lambda m: m.group(1) + mark(key), body, count=1, flags=re.S)
        parts.append(f'<section class="chapter"><p class="no">{c["label"]}</p>'
                     f'<h1 id="{c["slug"]}">{mark(c["slug"])}{c["title"]}</h1>'
                     f'<article class="note-body">{body}</article></section>')
    today = datetime.date.today().isoformat()
    katex = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
    return keys, f"""<!DOCTYPE html><html lang="{lang}"><head><meta charset="utf-8"><title>{t["title"]}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:ital,wght@0,400;0,500;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="/assets/css/main.css"><link rel="stylesheet" href="{katex}/katex.min.css">
<script defer src="{katex}/katex.min.js"></script><script defer src="{katex}/contrib/auto-render.min.js"></script>
<style>{CSS}</style></head><body><div class="book">
<section class="cover"><h1>{t["title"]}</h1><p>{t["sub"]}</p><p>Sitong Zhang</p><p>{t["draft"]} · {today}</p></section>
<section class="toc"><h1>{t["toc"]}</h1>{toc}</section>{"".join(parts)}</div>
<script>{widows_js}
document.addEventListener("DOMContentLoaded", function () {{
  document.querySelectorAll(".note-body").forEach(function (b) {{
    renderMathInElement(b, {{ delimiters: [{{left:"\\\\[",right:"\\\\]",display:true}},{{left:"\\\\(",right:"\\\\)",display:false}},{{left:"$$",right:"$$",display:false}}], throwOnError: false }});
  }});
  noWidows();
}});</script></body></html>"""


def print_pdf(url, out):
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--generate-pdf-document-outline", "--virtual-time-budget=30000",
                    f"--print-to-pdf={out}", url], check=True, stderr=subprocess.DEVNULL, timeout=300)


def main():
    site, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]).resolve()
    lang = sys.argv[3] if len(sys.argv) > 3 else "zh"
    base = sys.argv[4] if len(sys.argv) > 4 else "http://127.0.0.1:4000"
    layout = (pathlib.Path(__file__).resolve().parent.parent / "_layouts" / "note.liquid").read_text()
    widows_js = layout[layout.index("function noWidows()"):layout.rindex("</script>")]
    chapters = [chapter(site, slug, n, lang) for n, slug in enumerate(CHAPTERS)]
    draft = site / "book-draft.pdf"
    keys, text = render(chapters, {}, widows_js, True, lang)
    (site / "book.html").write_text(text)
    print_pdf(f"{base}/book.html", draft)
    sheets = subprocess.run(["pdftotext", "-layout", str(draft), "-"], check=True, capture_output=True, text=True).stdout.split("\f")
    pages = {keys[int(i)]: n for n, s in enumerate(sheets, 1) for i in re.findall(r"@@(\d+)@@", s)}
    missing = [k for k in keys if k not in pages]
    if missing:
        sys.exit(f"no page found for {missing}")
    (site / "book.html").write_text(render(chapters, pages, widows_js, False, lang)[1])
    print_pdf(f"{base}/book.html", out)
    print(f"wrote {out}: {len(chapters)} chapters, {len(keys)} contents entries")


main()
