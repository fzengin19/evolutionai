# Findings

## Outcome: invalid preflight

The `lr=0.005` arm did not complete its first optimizer step. Its fixed
validation measurement at step 0 completed, but the following training segment
returned `steps_used=0`. The test is therefore invalid under the registered
validity gate and gives no evidence about learning-rate quality.

Observed values:

- Model: direct-tied scale-1, 8,896,146 parameters.
- Batch plan: micro-batch 1536, accumulation 1, sequence length 256
  (393,216 tokens per attempted optimizer step).
- Initial fixed validation loss: `10.210678195953369`.
- Peak reserved CUDA memory: `14.617 GiB`.
- Completed optimizer steps: `0 / 200`.

The train loop catches its internal runtime failure and terminates the segment
without exposing the original exception to this experiment. The recorded result
therefore establishes only that this batch geometry is not a reliable launch
candidate in the real compiled training path; it does not attribute the failure
to a particular CUDA allocation.

The `lr=0.01` arm was deliberately not run. Learning rate does not change the
memory geometry of the first update, so it could not make this failed preflight
informative. A smaller batch geometry must first complete a full short segment;
only then should the two learning rates be compared.
