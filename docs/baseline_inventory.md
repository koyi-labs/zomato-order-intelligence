# Baseline artifact inventory

Captured 2026-12-13 23:41 UTC at commit `7505851` on branch `capstone/claude-implementation`,
before any implementation work. Hashes are SHA-256 of the working-tree bytes after
repo-local `core.autocrlf=false` renormalisation (see docs/progress.md, Phase 0).

Reference copy preserved unchanged at:
`D:/zomato-order-intelligence-main/zomato-order-intelligence-main` (extracted GitHub ZIP).

| Path | Bytes | SHA-256 |
| --- | ---: | --- |
| `data/anomaly_truth.csv` | 849 | `f6220ade8d790b1d7df650a6a2c304a16a567a570eb108e47c6e7ff515b2de9f` |
| `data/customers.csv` | 60357 | `5f9a38f4e2584e21538d8d0b9315e526955c69d899156caf60942144378b50c5` |
| `data/generate_data.py` | 11824 | `84057653e0b4e86bdf153e13d3be7a55580d44242e2814df267301adfdf9052f` |
| `data/golden_set.json` | 1781 | `412a76dc2c5d4e5bc0f5f53cd1f7c7cacc9325bc823dd6c351a819da7fced189` |
| `data/help_center.json` | 2677 | `ec9aad976efa413857577827094680c7c7fd8cddc12810639f8ebf921d9c1720` |
| `data/interactions.csv` | 187605 | `277a9c3b28dece7640d45f5e8243b4ad4b805709c49d9bf84e0f6a689e222fd5` |
| `data/orders.csv` | 1032147 | `c56bdc1bb5c7bfb83766184598c08e41b4799b5497c4ffdce55bbe743e9ccd65` |
| `data/restaurants.csv` | 5799 | `f72e23b27c5521a982e62f865a46e6a28c41c2af04d6e39a4904aa2c5b8c2631` |
| `data/test.csv` | 210322 | `c9b273b49aee6395abb4954a8c412ada18b5db92154db6dcb6a67ecde2bec858` |
| `data/test_imputed.csv` | 211446 | `8d748e82237b9026d6246e90949cb2f48c217a587d9f0a9a10d0ad6eb87dda84` |
| `data/tickets.csv` | 35476 | `ca8371669cdc407f30f6e829bd7e7332a3fbb8c3c09b239774764069d91449bc` |
| `data/train.csv` | 840396 | `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d` |
| `data/train_imputed.csv` | 844900 | `2188b0ebae919deaea81537ffe2c8a928c5692dacdc34a13cdf0935e7a927fcf` |
| `experiments/experiment_log.csv` | 3243 | `8e447a95623de5305fc9d184fcaf0b552ecfc0d9b828ae4db9dd2adcb3801168` |
| `models/cancel_mlp.pt` | 25141 | `c08bc47ed59d1e20705b917e65971062e9731b7766da1cb0a9241e60948eb0e6` |
| `models/cancel_pipeline.joblib` | 3574 | `4c01d8dbd123017e7ae65b16928506c603c51282ba4bf27a1b16ddd27fe39386` |
| `models/cancel_threshold.json` | 360 | `5633f2b8fed239376f9d71b0ca79a1818512014ecebdaa91fa9c09199e29a66f` |
| `models/eta_pipeline.joblib` | 3468 | `587c9e11fe522d71ff79a51902271ddac3d8efc2930442f3a54476eeb6eff6f7` |
| `prompts/judge.txt` | 365 | `4f35eb6f6a1fae2378154e196d7c5aff4ae31e48472280f4445dcb5b1b21e798` |
| `prompts/rag_answer.txt` | 417 | `62f015b0b4db6518a045e52b3c883869d9e3068f030c79671616797c5d30bd6c` |
| `prompts/triage_few_shot.txt` | 1640 | `ca9bfd501803b68286a3de94b1d6f03a92d5eb9338d23579b141b6dc9f80f5af` |
| `prompts/triage_zero_shot.txt` | 350 | `61b4c7775d068fbcfd56d523d22cd10537e40531249e9da7d0dadb27c8846b18` |
| `reports/partA_data_audit.md` | 10423 | `29a9f7c06b246a9053eafffb09a99a13aeaf3c77a85ed18299d2a26f6129eda0` |
| `reports/partB_cancel_risk.md` | 15716 | `ba715dc93e46a1e3d4275b213ca66a89a0e142b133849732f458951a9e602f53` |
| `reports/partB_eta_model.md` | 21959 | `2a049254a88e40d4398022144a3a22d9c79992445cab4164942bf4970e081155` |
| `reports/partB_neural_challenger.md` | 6017 | `c4b7413f0522431ce154a53e157a4d0150dd26b9c8c7f8cc701dea2fe3a1f821` |
| `reports/partC_customer_intelligence.md` | 7253 | `8e26ec20b6b482153a6a1789314730fd89d05d101cebe32d50b302e2b0ca18ae` |
| `reports/partD_support_assistant.md` | 7067 | `a538925960c961d5c803852dbe4eb7278803c560e52cf201ac6271002c4017d6` |
