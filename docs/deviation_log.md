Deviations from the preregistration



Preregistration: https://osf.io/nzw39/overview (27 November 2026). Frozen code commit: 2bbf93cf2d411436a8d55261dd44c7aa7d0e7cb1 (26 November 2026, 16:38 +0700; branch preregistration-freeze, tag prereg-freeze).



Dates and times below come from file metadata, repository records and execution logs, and are in UTC+7. This log follows Section 3.10 of the manuscript; the numbering is the same.



Deviations

HAC variance fallback. The preregistration does not say how a non-positive HAC variance in the Diebold–Mariano test is handled. The H4 script returns p = 1 only in that case and prints a warning. A p-value that is NaN for any other reason is excluded from the Holm correction instead of being set to 1.

H5 test direction. The registered wording ("not larger") is implemented as a one-sided paired Wilcoxon test of the alternative that the hybrid's deviation is smaller. This is the zero-margin form of the test, not a non-inferiority test with a positive margin.

Model Confidence Set composition. The preregistration restricts the MCS to five models, but a first run was computed over all 15 forecast sets. The reported table is the repeat run restricted to the five registered models; the 15-set run is not used.

Size of the independent subset. The sensitivity analysis on stocks never analysed before contains 23 stocks instead of the 30 stated in the preregistration, because seven of those 30 candidates were excluded by the jump filter.

Data-start criterion (MIKA). Criterion (a) requires prices from 1 January 2013 or earlier. Because 1 January is not a trading day, it is read as the first trading day of 2013 (2 January 2013). MIKA starts on 24 March 2015 and does not meet the criterion, but it was kept in the main 33-stock analysis because it passed the jump and test-block criteria and was judged to improve the representativeness of the universe. Date of decision: 30 November 2026. An analysis without MIKA (outside the preregistration) is reported in the manuscript; without MIKA, H3 for EWMA at h = 1 also meets both criteria (Holm p = 0.030, against 0.069 with MIKA).

Analysis configuration. The registered run uses seeds 42, 43 and 44 and a jump threshold of five (--max-jumps 5). All seven excluded candidates have six or more jumps, so the final 33-stock universe is consistent with a threshold of five. The saved forecast files do not record seeds or commit identifiers, and the final forecasting command was not located in the available command history. No evidence was found that other seeds or jump-threshold settings were used for the reported results. The eight Python scripts of commit 2bbf93cf2d411436a8d55261dd44c7aa7d0e7cb1 matched the copies in the run folder, apart from line endings, when inspected on 30 November 2026. This commit is the one used for the final run.

Market-regime series. The preregistration specifies a market regime built from the IHSG (^JKSE). The original main run, and earlier versions of the manuscript, instead used the equal-weighted average return of the retained stocks. The analysis was rerun with the IHSG on 1 December 2026, after the proxy-based results were known, using the saved forecasts of the main run. The IHSG-based results are reported as primary, as registered; the proxy-based results are reported as superseded. The rerun used a different computing platform, so quantities involving GARCH models differ very slightly; H1 and H4, which do not depend on the market regime, are reported from the original output. The IHSG file (data/raw/JKSE.csv; 4,091 daily closes, 4 January 2010 to 11 November 2026) lacks 52 dates on which BBRI traded; on those dates the most recent index volatility is carried forward. A variant that carried the regime label forward instead gave H2 ratios of 0.9958 and 0.9942 at h = 3 and h = 7 (raw p = 0.045 and 0.047); the reported values are 0.9956 and 0.9944 (raw p = 0.042 and 0.050). Neither variant changes a verdict, because the Holm-adjusted p-values at h = 3 and h = 7 are at least 0.33.

Code for H4 and H5. The preregistration specified that the analysis code was frozen in the commit above. The frozen commit did not contain the EWMA+GJ comparator required for H4 and did not implement the crisis-regime filter required for H5. These analyses were implemented in a separate script, code/bbca\_prob\_h4h5.py, which was therefore not frozen at registration. File metadata: created 27 November 2026, 13:12; last modified 27 November 2026, 18:03.

Definition of the H5 crisis sample. The preregistration defines H5 on crisis blocks. The original H5 results used only test origins dated from 1 February 2020 to 30 June 2021. The reported H5 results now follow the registered block definition. The block-based analysis was run on 1 December 2026, after the date-window results were known. Both versions are reported, and H5 is not supported under either.

Data download



The Yahoo Finance daily adjusted-price files were not all downloaded at the same time. According to file-creation times, the files of the ten exploratory-sample stocks (BBCA, BBRI, BMRI, BBNI, TLKM, ASII, UNVR, ICBP, ADRO, ANTM) were created on 11 November 2026, those of 12 further stocks (AKRA, CPIN, EXCL, INCO, INDF, ITMG, JPFA, KLBF, MEDC, PGAS, PTBA, SMGR) on 22 November 2026, and those of the remaining 11 stocks (ACES, BSDE, CTRA, HRUM, INTP, JSMR, MIKA, MNCN, PWON, SCMA, TBIG) on 27 November 2026, between 13:23:33 and 13:23:41. All series are truncated at a common end date of 11 November 2026. The IHSG file (JKSE.csv) was downloaded one day after preregistration. SHA-256 hashes of the 33 price files are in price\_files\_sha256.csv.



SHA-256 of JKSE.csv: 8dbdc04b1681b960a38f5826a7b059edc537b95b5abb844ae78bfc3c3bca21ca for the file with Windows (CRLF) line endings, and 7cda53986c6ccfaef7f2c6742dbe72181f25ba436cb6cc4b110cbd5fd4bbf13f for the copy with LF line endings stored in this repository.



Prior exposure to results

Ten of the 40 candidate stocks (BBCA, BBRI, BMRI, BBNI, TLKM, ASII, UNVR, ICBP, ADRO, ANTM) formed the sample of an earlier exploratory study in which H1–H3 had already been computed. The author therefore had foreknowledge of the pattern of H1–H3 results for these stocks. The preregistration states that there was no such foreknowledge for the remaining stocks, the crisis blocks, or H4 and H5.

A project output file time-stamped 27 November 2026, 13:16 contains H4 results for the ten exploratory-sample stocks over 750 test days, with Diebold–Mariano statistics of 2.65, 1.88 and 1.43 at h = 1, 3 and 7 (not favouring the hybrid). The file contains no H5 result. The output was not viewed before preregistration.

