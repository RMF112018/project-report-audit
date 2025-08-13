hb-packager
===========

CLI to normalize construction Forecasts (CSV/XLSX), Budget PDFs, and JCHR PDFs into a master cost code crosswalk.

Quickstart
----------

```bash
# (optional) create a venv
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# show help
python -m hb_packager.cli -h

# run with inputs and knowledge directory
python -m hb_packager.cli --in samples --out out --knowledge knowledge

# print header maps and coverage
python -m hb_packager.cli --in samples --out out --knowledge knowledge --print-maps
```

Outputs
-------
- forecast_normalized.csv
- budget_normalized.csv
- jchr_normalized.csv
- master_cost_codes.csv
- manifest.json
- log.txt

The tool is resilient to missing sources. If some classes are absent, it still runs and writes empty CSVs and a manifest with warnings.

### macOS notes
- First run of an unsigned app may be blocked. To allow:
  1) Right-click `HB Packager.app` → Open → Open.
  or
  2) `xattr -dr com.apple.quarantine "HB Packager.app"`

- Optional (enterprise): Sign & Notarize
```bash
codesign --deep --force --sign "Developer ID Application: <YOUR NAME (TEAMID)>" "dist/HB Packager.app"
xcrun notarytool submit "dist/HB_Packager.dmg" --keychain-profile "<PROFILE>" --wait
```


