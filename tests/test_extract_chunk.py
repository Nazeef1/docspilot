from docspilot.chunker import chunk_markdown, estimate_tokens
from docspilot.extract import extract_html, extract_markdown

HTML = """
<html><head><title>Guide - Lib</title></head><body>
<nav>Home Docs</nav>
<article>
  <details><summary>Promo banner</summary><p>Buy now</p></details>
  <h1 id="guide">Guide<a class="headerlink" href="#guide">¶</a></h1>
  <p>Use <code>Depends</code> to declare a <dfn title="x">dependency</dfn>.</p>
  <h2 id="install">Install</h2>
  <ul><li>Run <code>pip install lib</code></li><li>Import it</li></ul>
  <div class="tabbed-set"><div class="tabbed-content">
    <div class="tabbed-block"><pre><code>print("py310")</code></pre></div>
    <div class="tabbed-block"><pre><code>print("py38")</code></pre></div>
  </div></div>
  <table><tr><th>Name</th><th>Type</th></tr><tr><td>q</td><td>str</td></tr></table>
  <p>See <a href="/other/">other page</a> and <a href="https://x.org/#frag">x</a>.</p>
  <code></code>
</article>
<footer>Copyright</footer>
</body></html>
"""


def test_extract_html_keeps_structure_and_drops_boilerplate():
    page = extract_html(
        HTML,
        "https://docs.example.com/guide/",
        "article",
        remove_selectors=["details:-soup-contains('Promo')"],
    )
    md = page.markdown
    assert page.title == "Guide"
    assert md.startswith("# Guide {#guide}")
    assert "## Install {#install}" in md
    assert "Use `Depends` to declare a dependency." in md  # inline elements stay in one paragraph
    assert "- Run `pip install lib`" in md
    assert '```\nprint("py310")\n```' in md and "py38" not in md  # only the first code tab is kept
    assert "Name | Type" in md and "q | str" in md
    for junk in ("Home Docs", "Copyright", "¶", "Promo"):
        assert junk not in md
    assert "``" not in md.replace("```", "")  # empty inline code elements are dropped
    assert "https://docs.example.com/other/" in page.links
    assert "https://x.org/" in page.links


def test_extract_markdown_title():
    page = extract_markdown("intro\n# Real Title\ntext", "https://x/y.md")
    assert page.title == "Real Title"


MD = """# Tutorial {#tutorial}

Intro paragraph.

## Path params {#path-params}

First paragraph about path params.

```python
@app.get("/items/{id}")
def read(id: int):
    return id
```

### Order matters {#order}

Declare fixed paths first.
"""


def test_chunker_heading_paths_and_anchors():
    chunks = chunk_markdown(MD, "Tutorial", target_tokens=200)
    by_heading = {c.heading: c for c in chunks}
    assert set(by_heading) == {"Tutorial", "Tutorial > Path params", "Tutorial > Path params > Order matters"}
    assert by_heading["Tutorial > Path params"].anchor == "path-params"
    assert "```python" in by_heading["Tutorial > Path params"].text
    assert (
        by_heading["Tutorial > Path params > Order matters"]
        .contextual_text()
        .startswith("Tutorial > Path params > Order matters")
    )
    assert [c.ord for c in chunks] == list(range(len(chunks)))


def test_chunker_packs_splits_and_keeps_code_whole():
    paras = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(10))
    code = "```\n" + "\n".join(f"line_{i} = {i}" for i in range(20)) + "\n```"
    chunks = chunk_markdown(
        f"# T\n\n{paras}\n\n{code}", "T", target_tokens=120, max_tokens=200, overlap_tokens=60
    )
    assert len(chunks) > 3
    assert all(c.tokens <= 260 for c in chunks)
    code_chunks = [c for c in chunks if "line_0" in c.text]
    assert len(code_chunks) == 1 and "line_19" in code_chunks[0].text


def test_chunker_splits_oversized_code_block():
    code = "```\n" + "\n".join(f"value_{i} = compute({i})" for i in range(400)) + "\n```"
    chunks = chunk_markdown(f"# T\n\n{code}", "T", target_tokens=100, max_tokens=150)
    assert len(chunks) > 5
    assert all(c.text.startswith("```") and c.text.endswith("```") for c in chunks)
    assert all(estimate_tokens(c.text) <= 170 for c in chunks)


def test_text_hash_changes_with_content():
    a = chunk_markdown("# T\n\nhello", "T")[0]
    b = chunk_markdown("# T\n\nhello!", "T")[0]
    assert a.text_hash != b.text_hash
