# NeuroSelect manuscript submission checklist

The journal-neutral manuscript can be assembled before the external gates are complete. Actual
submission remains fail-closed.

## Reproducible files

- [x] Frozen publication protocol and source-manifest pins.
- [x] Clean publication display with ten tables and five figures.
- [x] Full journal-neutral manuscript source.
- [x] Verified bibliography with persistent source URLs.
- [x] Quantitative claim ledger.
- [x] Reproducible DOCX assembler and artifact manifest.
- [x] Tracked LaTeX manuscript and BibTeX bibliography.
- [x] Self-contained LaTeX bundle with vector figures.
- [x] Successful Tectonic compilation.
- [x] Page-by-page DOCX and PDF rendering and visual inspection.
- [ ] Clean post-commit manuscript rebuild without `--allow-dirty`.

## Scientific review

- [ ] Obtain a review from a supervisor or independent BCI researcher.
- [ ] Ask the reviewer to check EEG terminology, participant-level uncertainty, calibration
  interpretation, counterfactual boundaries, and whether the paper's contribution is stated at the
  right strength.
- [ ] Record and resolve reviewer comments without replacing unfavorable frozen outcomes.
- [ ] Run the full repository verification suite after revisions.

## Institutional and author metadata

- [ ] Obtain an appropriate determination or accepted wording for secondary use of public,
  deidentified Study P data; do not independently assert exemption.
- [x] Record the author as `Independent Researcher, Innsbruck, Austria`; no University of
  Innsbruck affiliation is claimed.
- [x] Confirm that Neuroinformatics requires an active correspondence email but does not require
  an institutional email for an unaffiliated author.
- [x] Confirm ORCID (`https://orcid.org/0009-0005-5436-4445`).
- [x] Confirm active correspondence email (`nick.somitsch@student.uibk.ac.at`).
- [x] Confirm funding statement.
- [x] Confirm competing-interest statement.
- [x] Confirm final CRediT roles.
- [x] Confirm sole authorship. A reviewer becomes an author only after a qualifying intellectual
  contribution and acceptance of responsibility.
- [x] Confirm the tracked OpenAI Codex assistance disclosure.
- [x] Confirm that the manuscript is unpublished and is not under consideration by another
  journal.

## Venue preparation and archive

- [x] Mark the RBET/Taylor & Francis open-access inquiry not applicable after selecting the
  Neuroinformatics subscription route.
- [x] Select the Neuroinformatics €0 subscription route; RBET APC coverage is not being relied
  upon.
- [x] Reserve the version-specific Zenodo DOI (`10.5281/zenodo.21793545`) and add it to the tracked
  release metadata.
- [ ] Recheck the selected journal's current author instructions immediately before submission.
- [ ] Adapt title page, abstract length, headings, reference style, figure placement, declarations,
  and supplementary files without changing the evidence hierarchy.
- [ ] Prepare a cover letter that describes the work as offline computational Original Research.
- [ ] Explicitly state that no participant used NeuroSelect and that counterfactual phrases were not
  participant-authored selections.
- [ ] Generate and archive the final clean submission manifest.
- [ ] Build and independently verify deterministic source and public-evidence archives twice.
- [ ] Create annotated tag `v0.1.0`, publish the exact GitHub release, upload identical files to
  Zenodo, download once, and verify every checksum.
