Sentinel-5P TROPOMI's level-2 products over the CAMS Europe domain (30 to 72° N, 25° W to 45° E), binned on CAMS's 0.1° cells (420 rows by 700 columns, from the south-west), one asset a month and a product: `mean` (float32, NaN where no pixel passed) and `count` (uint16, pixels), shaped (day, row, column), and `about` (JSON: unit, variable, QA, orbits, processor versions). A day's value is the mean of the pixels above the product's QA whose centre fell in the cell, over the overpasses that day.

- `tropomi-no2-<year>-<month>.npz`: the tropospheric NO₂ column (`nitrogendioxide_tropospheric_column`), 10¹⁵ molecules cm⁻², `qa_value` above 0.75.
- `tropomi-co-<year>-<month>.npz`: the total CO column (`carbonmonoxide_total_column`), 10¹⁸ molecules cm⁻², `qa_value` above 0.5.
- `tropomi-aai-<year>-<month>.npz`: the UV aerosol index at 354/388 nm (`aerosol_index_354_388`), no unit, `qa_value` above 0.8.

Source: the Sentinel-5P level-2 offline products (`S5P_OFFL_L2__NO2___`, `S5P_OFFL_L2__CO____`, `S5P_OFFL_L2__AER_AI`), read from the AWS Open Data bucket `meeo-s5p` (MEEO). Contains modified Copernicus Sentinel data (ESA, the European Union), processed by Panache; the [Sentinel data legal notice](https://sentinel.esa.int/documents/247904/690755/Sentinel_Data_Legal_Notice) makes it free, full and open. Assets are added by the `TROPOMI` workflow.
