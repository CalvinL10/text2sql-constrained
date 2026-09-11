"""
Figure 3: Two-Stage Execution Feedback Pipeline for Text-to-SQL
Generates a vertical flowchart in academic style using graphviz.
Output: fig3_execution_pipeline.pdf
"""

import graphviz

dot = graphviz.Digraph(
    "fig3_execution_pipeline",
    format="pdf",
    engine="dot",
)

# ── Global graph / node / edge defaults (academic style) ──────────────
dot.attr(
    rankdir="TB",
    splines="ortho",
    nodesep="0.6",
    ranksep="0.7",
    fontname="Helvetica",
    bgcolor="white",
    dpi="300",
)

dot.attr("node",
    fontname="Helvetica",
    fontsize="11",
    fontcolor="black",
    style="filled,rounded",
    fillcolor="white",
    color="black",
    penwidth="1.2",
    margin="0.25,0.15",
)

dot.attr("edge",
    fontname="Helvetica",
    fontsize="10",
    fontcolor="#333333",
    penwidth="1.2",
    arrowsize="0.8",
)

# ── Colours ───────────────────────────────────────────────────────────
C_START   = "#E8EAF6"   # light indigo
C_GREEDY  = "#E3F2FD"   # light blue
C_EXECUTE = "#FFF8E1"   # light amber
C_ACCEPT  = "#E8F5E9"   # light green
C_BEAM    = "#E3F2FD"   # light blue
C_CHECK   = "#FFF8E1"   # light amber
C_RECOVER = "#E8F5E9"   # light green
C_FALLBACK= "#FFEBEE"   # light red

GREEN  = "#2E7D32"
RED    = "#C62828"
GREY   = "#616161"
BLACK  = "#212121"

# ── Helper: percentage annotation ─────────────────────────────────────
def pct(text: str) -> str:
    return text

# ── Nodes ─────────────────────────────────────────────────────────────

# Start
dot.node("start", "Start", shape="oval", fillcolor=C_START, penwidth="1.5")

# Stage 1
dot.node("greedy", "Stage 1:\nGreedy Decoding", shape="box", fillcolor=C_GREEDY)

# Generated SQL (informational label – shown as a thin box)
dot.node("gen_sql", "Generated SQL", shape="note",
         fillcolor="white", color=GREY, fontsize="10", style="filled")

# Execute on SQLite (diamond)
dot.node("exec1", "Execute on SQLite", shape="diamond",
         fillcolor=C_EXECUTE, color=BLACK, penwidth="1.3",
         width="2.4", height="1.2", margin="0.3,0.2")

# Accept Query
dot.node("accept", pct("Accept Query\n(68.25 % of Test Set)"),
         shape="box", fillcolor=C_ACCEPT, color=GREEN)

# Stage 2
dot.node("beam", "Stage 2:\nBeam Search (k=5)\n+ Exec Validation",
         shape="box", fillcolor=C_BEAM)

# Check Executable Beams (diamond)
dot.node("exec2", "Check Executable Beams", shape="diamond",
         fillcolor=C_CHECK, color=BLACK, penwidth="1.3",
         width="2.8", height="1.2", margin="0.3,0.2")

# Recovered Query
dot.node("recover", pct("Recovered Query\n(31.55 %)"),
         shape="box", fillcolor=C_RECOVER, color=GREEN)

# Fallback
dot.node("fallback", pct("Fallback /\nTemp Retry\n(0.20 %)"),
         shape="box", fillcolor=C_FALLBACK, color=RED)

# ── Edges ─────────────────────────────────────────────────────────────

# Start -> Stage 1
dot.edge("start", "greedy", color=BLACK)

# Stage 1 -> Execute
dot.edge("greedy", "exec1", color=BLACK)

# Exec1 -> Accept  (Success – green)
dot.edge("exec1", "accept",
         label="  Success  ", fontcolor=GREEN, color=GREEN,
         penwidth="1.8", arrowsize="0.9")

# Exec1 -> Stage 2  (Execution Error – red)
dot.edge("exec1", "beam",
         label="  Execution Error  ", fontcolor=RED, color=RED,
         penwidth="1.8", arrowsize="0.9")

# Stage 2 -> Check Executable Beams
dot.edge("beam", "exec2", color=BLACK)

# Exec2 -> Recovered Query  (Found Executable – green)
dot.edge("exec2", "recover",
         label="  Found Executable  ", fontcolor=GREEN, color=GREEN,
         penwidth="1.8", arrowsize="0.9")

# Exec2 -> Fallback  (All Beams Fail – red)
dot.edge("exec2", "fallback",
         label="  All Beams Fail  ", fontcolor=RED, color=RED,
         penwidth="1.8", arrowsize="0.9")

# ── Render ────────────────────────────────────────────────────────────
output_path = dot.render(
    filename="fig3_execution_pipeline",
    directory=r"F:\project\test\course\csci566\test-to-sql",
    cleanup=True,
)

print(f"Flowchart saved to: {output_path}")
