# Validation table checks

The table builder reads the computed CSV files in a run's output directory. It checks the displayed values before writing the tables to the `paper` subdirectory. See `paper/index.csv` for the inputs to each panel and `paper/checks.csv` for the number of checked cells.

`display.csv` holds the reference numbers, signed changes, intervals and undefined-value marks at the precision used in the paper. Rows and columns start at one in each output table, excluding the header. These are independent checks. They do not supply the computed values. For Table S12, the statistics are arranged as one measurement per row. Reported differences use the original paired changes, so subtracting two displayed means can give a different answer.

`s11_locations.csv` contains the four Figure 3 panel keys and the signed WGS 84 coordinates from `USBF_SpaceNet7_validation/figures/table_s11_examples.csv` in the validation inputs. The builder joins them by panel when the score output lacks coordinates. Table S11 keeps identifiers, dates, coordinates and area changes in separate fields.

The main footprint analysis uses seven scenes. The complementary six and the pooled thirteen appear in Tables S13–S16. The Los Angeles County assessment uses a separate set of 30 buildings after exclusion of LA11. The two groups of 16 used for opening and whole-building comparisons share 15 cases. The external segmentation tests in S4 are independent of all three samples.
