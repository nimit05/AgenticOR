# Submission checks

The companion tester lives outside this repository. This directory versions the two files that change
its package checks. From the AgenticOR checkout, install them into an existing sibling tester and run
its offline regression tests.

```sh
cp integrations/tester/practice/precheck.py ../tester/practice/precheck.py
cp integrations/tester/checks/test_precheck.py ../tester/checks/test_precheck.py
export FIVE_PROTECT_ROOT="$PWD"
(cd ../tester && "$FIVE_PROTECT_ROOT/starter/.venv/bin/python" -B -m unittest checks.test_precheck)
```

Use `../tester/frontier check "$PWD/state/review"` for the offline check of a staged directory.
The checker only recommends submission once every changed solver is covered. A partial check may
reuse a direct comparison with identical new and reference hashes, requirements, problem data,
public inputs, image, generator files and evaluation mode. The prior comparison must cover at
least the requested number of cases. The checker replays the recorded measurements and identifies
the source report and its hash. Older reports without environment fingerprints require a fresh
check for new decisions. Missing evidence gives `NOT FULLY TESTED`. A blocking error anywhere
in the package still gives `DO NOT SUBMIT`.

Reference selection checks the archived files against the original upload manifest.
Neither the check nor its tests submit any files to the portal.
