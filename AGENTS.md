This is a Blood package (`package.blood` + `.blood` files).
Run `blood guide` for syntax/laws, `blood guide std` for typed stdlib signatures, and `blood guide list` for all topics.
Run `blood check` and `blood test` after edits (both auto-sync disk).
The project's folder holds the package `orge` (boosting), and `learn/` the package `orge-learn` (scikit-learn's methods), which uses it. `orge` must not depend on `learn/`. `tests/all.sh` runs everything.
