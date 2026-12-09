"""Graphviz flowcharts, rendered with st.graphviz_chart (no system Graphviz needed).

If you change the prompts or the verification logic, update these labels so the
diagrams keep describing what the code actually does.
"""

_BASE = """
  graph [bgcolor="transparent", fontname="Helvetica", pad="0.25", nodesep="0.35", ranksep="0.45"];
  node  [shape=box, style="filled", fillcolor="#FFFFFF", color="#BBBBBB",
         fontname="Helvetica", fontsize=11, fontcolor="#222222", margin="0.18,0.10", penwidth=1.1];
  edge  [color="#888888", arrowsize=0.7, fontname="Helvetica", fontsize=9, fontcolor="#666666", penwidth=1.0];
"""

_ACCENT = 'fillcolor="#1F4E79", fontcolor="#FFFFFF", color="#1F4E79"'
_SOFT = 'fillcolor="#F3F5F8", color="#B8C4D2"'
_OK = 'fillcolor="#FFFFFF", color="#2E6B3A", fontcolor="#2E6B3A"'
_NORM = 'fillcolor="#FFFFFF", color="#888888", fontcolor="#444444"'
_BAD = 'fillcolor="#FFFFFF", color="#A4262C", fontcolor="#A4262C"'
_DEC = 'shape=diamond, style="filled", fillcolor="#FFFFFF", color="#888888", fontsize=10, margin="0.05,0.05"'


def pipeline_dot() -> str:
    return f"""
digraph pipeline {{
  rankdir=TB; {_BASE}
  pdf     [label="PDF upload", {_ACCENT}];
  valid   [label="Valid PDF\\nwith text?", {_DEC}];
  stop    [label="Clear error\\nshown to user", {_BAD}];
  pages   [label="Text per page"];
  chunks  [label="Page-aware chunks"];
  subgraph cluster_r {{
    label="BM25 retrieval, once per section"; fontsize=10; fontcolor="#666666";
    style="rounded,dashed"; color="#BBBBBB";
    r1 [label="Problem", {_SOFT}]; r2 [label="Method", {_SOFT}];
    r3 [label="Key findings", {_SOFT}]; r4 [label="Limitations", {_SOFT}];
  }}
  prompt  [label="Prompt template + variables\\n(chunks, refinement)"];
  llm     [label="LLM JSON (Gemini, Groq fallback)\\n(one call per prompt) ", {_ACCENT}];
  json    [label="JSON: finding + chunk id + exact quote"];
  verify  [label="Python quote check"];
  ui      [label="Summary with pages, quotes and labels", {_OK}];
  {{ rank=same; valid; stop; }}

  pdf -> valid; valid -> stop [label="  no"]; valid -> pages [label="  yes"];
  pages -> chunks; chunks -> r1; chunks -> r2; chunks -> r3; chunks -> r4;
  r1 -> prompt; r2 -> prompt; r3 -> prompt; r4 -> prompt;
  prompt -> llm -> json -> verify -> ui;
}}
"""


def baseline_flow_dot() -> str:
    return f"""
digraph baseline {{
  rankdir=TB; {_BASE}
  in   [label="Retrieved chunks\\nfor each section", {_SOFT}];
  read [label="Read the evidence"];
  write[label="Write findings directly\\nfor each section"];
  cite [label="Attach chunk id +\\nexact quote"];
  out  [label="JSON summary", {_ACCENT}];
  in -> read -> write -> cite -> out;
}}
"""


def cot_flow_dot() -> str:
    return f"""
digraph cot {{
  rankdir=TB; {_BASE}
  in   [label="Retrieved chunks\\nfor each section", {_SOFT}];
  s1   [label="Step 1 · List every dataset,\\nnumber and comparison\\n(reasoning notes)"];
  s2   [label="Step 2 · Decide which\\nare the main results"];
  s3   [label="Step 3 · Place each in\\nthe right section"];
  s4   [label="Step 4 · Write findings with\\nchunk id + exact quote"];
  chk  [label="Every section\\nhas evidence?", {_DEC}];
  ns   [label="Say “not stated\\nin the paper”", {_NORM}];
  out  [label="JSON summary\\n+ reasoning notes", {_ACCENT}];
  in -> s1 -> s2 -> s3 -> s4 -> chk;
  chk -> out [label="yes"]; chk -> ns [label="no"]; ns -> out;
}}
"""


def verification_dot() -> str:
    return f"""
digraph verify {{
  rankdir=TB; {_BASE}
  q    [label="Quote from\\nthe model", {_ACCENT}];
  d1   [label="Exact match in\\ncited chunk?", {_DEC}];
  d2   [label="Match after\\nnormalising?", {_DEC}];
  d3   [label="Found in another\\nretrieved chunk?", {_DEC}];
  d4   [label="Found in full text of\\npage + next page?", {_DEC}];
  ok   [label="Verified", {_OK}];
  norm [label="Verified ·\\nformatting", {_NORM}];
  fix  [label="Verified ·\\ncitation corrected", {_NORM}];
  bad  [label="Flagged ·\\nnot found", {_BAD}];
  {{ rank=same; d1; ok; }} {{ rank=same; d2; norm; }} {{ rank=same; d3; fix; }} {{ rank=same; d4; bad; }}
  q -> d1; d1 -> ok [label="yes"]; d1 -> d2 [label="no"];
  d2 -> norm [label="yes"]; d2 -> d3 [label="no"];
  d3 -> fix [label="yes"]; d3 -> d4 [label="no"];
  d4 -> norm [label="yes"]; d4 -> bad [label="no"];
}}
"""
