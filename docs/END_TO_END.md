# End-to-end frozen retrospective evaluation

First verify the complete matched repository from its root:

```sh
python -B code/evaluate.py --submission-root . --verify-only
```

This hashes 65 expected entries (23 code, 26 bundle, ten data, six documentation/dependency files), including the evaluator self-digest, without parsing event rows or loading models. Verify the evaluator itself using the separate package fingerprint. Any extra entries are outside the reviewed inventory; do not distribute them merely because listed files match. The root and code requirements files are identical.

For optional full retrospective replay, run from the package root with the dependencies in `requirements.txt` installed in a trusted environment:

```bash
python -I code/evaluate.py --submission-root . --out-dir ../reproduction_run --device cuda --acknowledge-retrospective
```

Use a new output directory outside the package. The script verifies the original pinned asset inventory and the documentation, joins predicted query keys to independently checked historical outcomes, and writes aggregate metrics and paired case-cluster bootstrap summaries. It does not write row-level predictions or fit models. It is not a new independent holdout. Use only trusted serialized assets. The original model bundle includes two duplicate data files for compatibility.

The V4.502 local integration run on all 60 prior pinned files reproduced the core metrics of all nine frozen models within the existing absolute 1e-6 metric tolerance; all confusion, first-alarm counts and fixed thresholds matched. At the stricter 1e-10 aggregate comparison, 14 of 1,407 values differed (all sequence LSTM; maximum absolute difference 3.1143e-7). The original row-level native-order sequence probability comparison was not exact. All 252 bootstrap comparison values differed under native pseudonym order (maximum absolute difference 0.0046677; 200 valid draws). The original case ordering is deliberately not distributed; the private archived-score replay reproduced all 1,407 point estimates and 252 bootstrap values exactly. Archived aggregate tables remain the reported numerical reference. Exact fresh refitting is not established. These checks do not certify anonymity or unrestricted redistribution.

The evaluation adapter retains the computational functions of the tested historical gate. The updated package changes inventory and documentation pins, not the inference or statistical comparison functions. The adapter's own integrity must be checked against the separate package fingerprint, not by self-authentication. The nine-model supplementary alarm summaries in `code/alarm_aggregates.json` are separate from the original statistical comparison schema. For archived supplementary tables, run `python -B code/verify_aggregates.py --out-dir ../aggregate_results` instead of replaying the models. This standard-library-only route regenerates 29 tables. Do not recursively publish unlisted files from the working directory.
