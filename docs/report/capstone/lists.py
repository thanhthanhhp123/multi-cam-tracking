"""Fill the lists of tables and figures from the captions in report.md -> report_build.md."""
import re
s = open("report.md", encoding="utf8").read()
tabs = re.findall(r"^: (Table [A-Z]?\d+)\. (.+)$", s, re.M)
figs = re.findall(r"^!\[(Figure \d+)\. (.+?)\]\(", s, re.M)
def clean(t):  # drop markdown, keep first sentence
    t = re.sub(r"`", "", t)
    return t.split(". ")[0].rstrip(".")
def table(rows):
    return "| Number | Caption |\n|---|---|\n" + "\n".join(f"| {n.split()[-1]} | {clean(c)} |" for n, c in rows) + "\n"
s = s.replace("[TODO: regenerate after final edit; Word: References → Insert Table of Figures.]", table(tabs))
s = s.replace("[TODO: regenerate after final edit.]", table(figs))
import os
if os.environ.get("BLUR") != "1":  # default: unblurred photos (media_nb/), see CLAUDE.md privacy section
    s = s.replace("](media/", "](media_nb/")
    s = s.replace(" Heads are blurred.", "")
    s = s.replace("(all photographs in this report are blurred)", "(the photographs in this copy are NOT blurred; this copy is for the examiners only and must not be published or shared)")
open("report_build.md", "w", encoding="utf8").write(s)
print(len(tabs), "tables", len(figs), "figures")
