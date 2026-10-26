# Liza — Stream A: Data and Perception Plan

## Scope

Stream A supports ZUPA’s data and perception work:

- Data acquisition
- Data preprocessing
- Perception
- Landmark detection
- Failure labeling

This document records current planning status only. It does not claim dataset access, consent approval, data collection, or perception results have been completed unless explicitly confirmed.

## Current priorities

1. Follow up on Flat’n’Fold dataset access.
   - Access granted by University of Glasgow Research Data Management via email; the temporary download link expires one week after the email. The link is intentionally not stored in this repository.
   - License: **CC BY 4.0**.
   - Citation: Zhuang, L., Fan, S., Ru, Y., Audonnet, F., Henderson, P. and Aragon-Camarasa, G. (2025), *Flat'n'Fold: A Diverse Multi-Modal Dataset for Garment Perception and Manipulation*, University of Glasgow, DOI: 10.5525/gla.researchdata.1881. Retrieved 2026-10-26.
   - Status: **Access granted; download and verify files, modalities, and usage conditions.**

2. Clarify IRB and consent requirements for FoldDemo-60.
   - Confirm whether recordings require IRB review, participant consent, or another institutional approval process.
   - Do not collect or use participant recordings until requirements are confirmed.
   - Status checked **2026-10-26** against repository records: no IRB/consent determination is recorded here; requirements remain to be confirmed.

3. Review the shared data contract.
   - Review the shared `Obs`, `Action`, `Demo`, and `Landmark` formats.
   - Confirm that data-acquisition and perception outputs can conform to the frozen landmark vocabulary and visibility representation.
   - Note any modality gaps, such as missing depth, calibration, or landmark annotations.
   - Status: **To be confirmed.**

## Current blockers

- **Flat’n’Fold data receipt:** Access is granted, but download and verification of files, modalities, and usage conditions remain outstanding. Retrieve the data before the temporary link expires.
- **IRB / consent for FoldDemo-60:** Repository status checked **2026-10-26**; no determination is recorded here. Requirements and approval status are **to be confirmed**.

## Expected outputs

- **Dataset access status**
  - A concise record of Flat’n’Fold access status, source details, allowed use, and known modality limitations.

- **Dataset statistics**
  - Counts and distributions based only on data that has been obtained and validated.
  - Examples may include episode count, duration, garment category, missing-modality rate, and corrupt-item count.
  - No statistics will be reported before the underlying data is available and inspected.

- **Proposed perception landmarks**
  - A reviewed mapping to the project’s shared landmark vocabulary:
    `collar`, `shoulder_L`, `shoulder_R`, `sleeve_L_cuff`, `sleeve_R_cuff`,
    `hem_L`, `hem_R`, `corner_TL`, `corner_TR`, `corner_BL`, `corner_BR`,
    and `centerline`.
  - Visibility and confidence rules for occluded, out-of-frame, or uncertain landmarks.

- **Data and perception handoff notes**
  - Source and version information.
  - Available modalities and known limitations.
  - Data-quality findings and unresolved issues.
  - Instructions for downstream users of the shared observation format.

## Team next steps

1. Confirm the Flat’n’Fold access request and document the result.
2. Confirm institutional IRB and consent requirements before recording FoldDemo-60 participants.
3. Review and ratify the shared `Obs`, `Action`, `Demo`, and landmark contract with the team.
4. Agree on a landmark-visibility and confidence-labeling convention.
5. Once a permitted source is available, inspect a small sample and report only observed dataset statistics.
6. Prepare concise handoff notes before perception outputs are used by model or evaluation work.

## Constraints

- Existing pipeline files are not modified as part of this plan.
- Unknown information is labeled **To be confirmed**.
- No data-access, consent, preprocessing, or perception-completion claims are made without supporting evidence.
