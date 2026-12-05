Overleaf source: Visual Goals for Human-to-Robot Motion Transfer

Upload this archive as an Overleaf project. Select main.tex as the main document
and XeLaTeX as the compiler. All figures and bibliography paths are relative.
Local verification uses Tectonic 0.17.0, a XeTeX-based engine. The supplied
neurips_2026.sty is unchanged from final_report_template.zip.

The five-page main body excludes Contributions, AI Disclosure, References,
and the appendix. The disclosure accurately describes AI assistance with
implementation, experiment execution, analysis, figures, and writing.

The project release includes model checkpoints, frozen protocols, source hashes,
measured results, reproduction commands, and recorded robot execution.
Report verification is in results/verification/report_qa.json of that release.

Project repository:
https://github.com/johnnyyueyang/cs230-robotics-deep-learning

Local build from the workspace:
.\outputs\egoverse_final\report\build_report.ps1 -Tectonic <path-to-tectonic.exe>
