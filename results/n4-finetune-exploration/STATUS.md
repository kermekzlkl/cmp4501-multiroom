# Interrupted fine-tuning run

The 5,000-episode process exited 143 before completion. All five seeds reached episode 4,000; checkpoints, source, logs and videos are preserved. `matched-4000-test.csv` evaluates the validation-selected checkpoint at or before episode 4,000 for both this condition and the original curriculum control on the same 100 test seeds. It is a completed matched-budget analysis of saved models, not a completed 5,000-episode training run. Recovered evaluation CSV files contain the observed log entries only.
