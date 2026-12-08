# Final 10P followup (VM51)

The GPU execution is a separately sealed continuation of the existing VM51 run. Do not restart the frozen GPU task or reuse its authorization.

Reproduction uses the original archive and the completed followup's receipt directory. In a **fresh analysis directory** copy the parent VM51 MASTER_EVIDENCE_INDEX.csv and BOOTSTRAP_DRAWS.npz, and copy the small frozen manifests/predictions and the accepted followup source records (or refer to the existing execution folder with --execution-source). Then run:

```powershell
.\.venv\Scripts\python.exe -B main\experiments\vm51_parameter_severity\inventory_followup.py --out <fresh_analysis> --supplement --execution-source <followup_run>/supplemental_execution
.\.venv\Scripts\python.exe -B main\experiments\vm51_parameter_severity\contrasts.py --out <fresh_analysis> --final
.\.venv\Scripts\python.exe -B main\experiments\vm51_parameter_severity\monotonicity.py --out <fresh_analysis>
```

The final report generator `followup_report.py` consumes the accepted local followup record, frozen predictions and parent Run. No GPU, no model fitting. Stable P identities, bootstrap draw order and receipt hashes are retained. Original 10% primary threshold; 3/5/7 sensitivity. The D04-only supplement is not an independent-image or complete-20D evaluation.
