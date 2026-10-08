#!/bin/bash
set -e
cd "/Users/zohebw/Desktop/DATA 298A/zupa-physical-ai/document"
OUT=ZUPA_Workbook1.md
FILES=(
  ZUPA_1.1_Background.md
  ZUPA_1.2_Requirements.md
  ZUPA_1.3_Deliverables.md
  ZUPA_1.4_Technology_Survey.md
  ZUPA_1.5_Literature_Survey.md
  ZUPA_2.1_Data_Management.md
  ZUPA_2.2_Methodology.md
  ZUPA_2.3_Organization_WBS.md
  ZUPA_2.4_Resource_Plan.md
  ZUPA_2.5_Schedule.md
  ZUPA_References_IEEE.md
)
# Title block (pandoc % metadata -> title page, not a TOC entry)
{
  printf '%% ZUPA — Workbook 1\n'
  printf '%% Team 4 · Akotiya · Dugyala · Lad · Verma · Waghu · DATA 298A · San José State University\n'
  printf '%% 7 October 2026\n\n'
} > "$OUT"
PB='\n\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n\n'
first=1
for f in "${FILES[@]}"; do
  if [ ! -f "$f" ]; then echo "MISSING $f"; exit 1; fi
  if [ $first -eq 0 ]; then printf "$PB" >> "$OUT"; fi
  cat "$f" >> "$OUT"
  printf '\n' >> "$OUT"
  first=0
done
echo "combined -> $OUT ($(wc -l < $OUT) lines)"
pandoc "$OUT" --toc --toc-depth=2 -o ZUPA_Workbook1.docx
echo "built ZUPA_Workbook1.docx"
