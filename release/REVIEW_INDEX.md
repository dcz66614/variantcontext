# REVIEW_INDEX — P055 VariantContext RC2

Commit: 402171c967b43bb1e191f5077be813552590c222
Source ZIP SHA-256: 4721054310465511d00a387f2223a1f00f2ead1ed58ceab8d69baa2a17748023
Files in release: 52

| File | Bytes | SHA-256 | Review pack |
|---|---:|---|---|
| .gitignore | 45 | b118bf50de49f1db872e36b2d35d4972e8dc1f3ab6985ab63e570727fc2d6298 | REVIEW_PACK_01.md |
| .streamlit/config.toml | 119 | 65f92ee0c8f0d64ade552dc031b2d5f3569c4a372fe7852b92ddfc3588694f62 | REVIEW_PACK_01.md |
| LICENSE | 1089 | e68a17a3d34f1bd6dec759678fa4649f9f1e4fc2c91ea1030976d8c37e242382 | REVIEW_PACK_01.md |
| README.md | 4916 | 524351f0091bd596e72525c3042247396e4a6c4211ba62bd561a752a7dc90dd3 | REVIEW_PACK_01.md |
| THIRD_PARTY_NOTICES.md | 833 | 11e6a2b17495cc834f6316464a8366377935283ee3a09048011fbfffb0e33cdc | REVIEW_PACK_01.md |
| docs/INPUT_SCHEMA.md | 4957 | 03deb64c253896ed77438b77b34132fd8f24741f7192c2d527b87ad50ef3623c | REVIEW_PACK_01.md |
| environment.md | 497 | 25d2224e722b3ac89cc24a083e4882d7016bcfe37d06807826f5901ef107e290 | REVIEW_PACK_01.md |
| evidence/E2E_LOG.md | 5372 | 96dd89829d7a9b1aae358379622706b24e5d94bcc41f12973e63f2b6c14ffd33 | REVIEW_PACK_01.md |
| evidence/PERFORMANCE.md | 2415 | d834736305b9a365d188237552de77bc5bd4da9ebad41c41b0302804822579ae | REVIEW_PACK_01.md |
| evidence/T011_REVIEW.md | 13889 | fe011984d0537f176d38c44ca16c719baeb92575a8fe2d0486921c4408caf9ac | REVIEW_PACK_01.md |
| evidence/screenshots/vc_a_stable.png | 349622 | 4da851d3192b5ebbef09fe98ad083dbb741757d315224277875a6f0044872041 | — (binary) |
| evidence/screenshots/vc_b_unstable.png | 358406 | 7d91b83070b4a922398eb1e83340ad5444a78e134dcde23073efbf4da3e4bb8e | — (binary) |
| evidence/screenshots/vc_d_invalid.png | 195705 | 5f20870115da67338d6e8512f8ba1042eb97e93d471d5ef0f5794ffad627be12 | — (binary) |
| examples/VC-A-stable.csv | 28946 | d6bac17929fabf8d4fda13a9f4c526b363026737ceace60f5ee2bc4291e8bb6c | REVIEW_PACK_02.md |
| examples/VC-B-unstable.csv | 29056 | f9d18963f1e3f899ba344ed8a3059f7fed87d6716ec8adc4b9bacded7850ef38 | REVIEW_PACK_02.md |
| examples/VC-C-scale-shift.csv | 41042 | 2aa86a5e23c3a9cdba17bdf0a27985630e9eac41a7d1b890b75b69f6a7a34f61 | REVIEW_PACK_03.md |
| examples/VC-D-invalid.csv | 28967 | de5e27c2dde584d9bd42f73dcc5a0fbb0316cd56996665d3c3f96cf13b4305d3 | REVIEW_PACK_04.md |
| pyproject.toml | 570 | e7ea5e5219bd455afe84f48570b35e68a74051e8f3b465a571e3293ed8a512c5 | REVIEW_PACK_04.md |
| requirements.lock | 700 | 6a973b9c3c3fa542904db1d272c2e26dcd2a2f4a6a1d5ab04566d6d622b0bb2e | REVIEW_PACK_04.md |
| scripts/capture_screenshots.py | 12230 | 6957a6b310897915046a7632d7f3b9230c6f166cfea41be5c25facebe77d0171 | REVIEW_PACK_04.md |
| scripts/verify_synthetic.py | 8704 | ab3d5ed74bb85949ea5110dc141a7c6ef7a829cc878f0b7f66b3a7c91ef651ae | REVIEW_PACK_04.md |
| src/variantcontext/__init__.py | 22 | 91447944015cec709e8aa7655f7e9d64e1e4508e7023a57fe3746911c0fc6fed | REVIEW_PACK_04.md |
| src/variantcontext/core/__init__.py | 48 | 3cede69b60b495cdf4e05db7879036ccf2c13f9652976514a4e256bbcdc80be7 | REVIEW_PACK_04.md |
| src/variantcontext/core/evaluate.py | 17225 | 227163ddd790dcf0157c1f1c64e929d76c104f551c462655f5e77261df27cf9a | REVIEW_PACK_05.md |
| src/variantcontext/core/metrics.py | 7815 | d41e8f6e1b21780ec8e08ab6b3964f541d74e9d638c199ad2f5489c9a2c07b06 | REVIEW_PACK_05.md |
| src/variantcontext/core/normalize.py | 1463 | 4bbb656c0813259b7cd25ad632f9e18d674068ae0161bf5cac82b52d2cfa1b6a | REVIEW_PACK_05.md |
| src/variantcontext/core/panel_search.py | 8465 | 1df1b3bc913e0ddb33510858ebb3bbc0c1a3406ec0c096d248578bc20a9a408b | REVIEW_PACK_05.md |
| src/variantcontext/core/rank.py | 2874 | 52be9626c0d89556df3137f31622ea6c49384f828b7137b27e14b544a0b0fe15 | REVIEW_PACK_05.md |
| src/variantcontext/core/schema.py | 5311 | 541b82d4207d451fee67082179b0c5fca16ca0b058ea41ef7df0415ca4457dab | REVIEW_PACK_05.md |
| src/variantcontext/core/validate.py | 14284 | e5c38a00c90cf695c0e5be66b34829850593481a1e90c6d8a43889b53ade69b8 | REVIEW_PACK_05.md |
| src/variantcontext/core/witnesses.py | 12338 | f1f8ffd9e5fb74de722ea5a82756a47fd97bb84b3deb78263b4963f868bf350d | REVIEW_PACK_06.md |
| src/variantcontext/io/__init__.py | 47 | 22f0a4e88b9d8f507d381d3299d8b97b3523d3253f37202bc9e1e9126671c7be | REVIEW_PACK_06.md |
| src/variantcontext/io/csv_io.py | 4344 | 8131f219721eaedbf7df2c5de57889d4f08c9a4de774f58ef994564d8b04cd9d | REVIEW_PACK_06.md |
| src/variantcontext/report/__init__.py | 50 | f15d3189de7470f877825741ea27bfa866028fe80e149482d0e929564a06e0be | REVIEW_PACK_06.md |
| src/variantcontext/report/export.py | 22609 | e65609fac046b11ddfee70455bdba4e8537d31b80a24ee10a265db5eccabd1b9 | REVIEW_PACK_06.md |
| src/variantcontext/synthetic/__init__.py | 53 | 9d8779b4bdf0cd5b9c1a8dff2e0a1d4b4e4397500db9e14f56b77a7002092673 | REVIEW_PACK_06.md |
| src/variantcontext/synthetic/generator.py | 4893 | f1e408dd1e3821025d7902119bac7df6ba27ab65655c8e47c4a4e9918df3268a | REVIEW_PACK_06.md |
| src/variantcontext/ui/__init__.py | 46 | d3afbbdeb2f3bb3e2dba9dfc67542521d6d876b9ff32ac1dc38eb3759e0a4f12 | REVIEW_PACK_06.md |
| src/variantcontext/ui/app.py | 35069 | 7b0ea8816acec479b4fa91d375aa527a08c8636d4c7114c505a08ac06aa8fb5d | REVIEW_PACK_07.md |
| src/variantcontext/ui/charts.py | 15176 | b92316fd4bf77eaa08dc2ca546101552b4fc299a1c1c4bb298e377eab0dc1574 | REVIEW_PACK_07.md |
| tests/core/test_holdout.py | 2977 | 4ce0467b0d66eeda44dd99ebefb5e95c836d304d80ba92a37797a6e60820392c | REVIEW_PACK_07.md |
| tests/core/test_panel_search.py | 11339 | ee4b4543116888c0b6506a966895b2ef89df02fcf5fb9b9caa725a474782a3d3 | REVIEW_PACK_08.md |
| tests/core/test_rank_metrics.py | 5945 | 1ee473dada11fe903103cc9ff73061ff1cd6ffc1feb186ef37a9629449909146 | REVIEW_PACK_08.md |
| tests/core/test_regression.py | 4342 | 76bd43284f3a258e90d8da2dedc9f30c5a615bc7e306e320b2002050071e6fcd | REVIEW_PACK_08.md |
| tests/core/test_synthetic_oracle.py | 5989 | 0eff0c73fd96a9a5bc0a430734c395f4bed024bb22b236e991c183a7de71bef4 | REVIEW_PACK_08.md |
| tests/core/test_validate.py | 4966 | 8fcefbb51c20d8ddb7f1240d88bd06208a5fc7c523b364bb91f3724e9f8b1338 | REVIEW_PACK_08.md |
| tests/e2e/test_offline_flow.py | 16177 | 51878cdaba626fe5d855fd56328b55f59aa41015b8b5e0bb9d0d2d145c29c513 | REVIEW_PACK_08.md |
| tests/io/test_csv_io.py | 3490 | fe6bf3a2fde46bb9154d35fc4dbe7aff1110dbbb50d398d2b0a1c0fbfe5983cc | REVIEW_PACK_08.md |
| tests/io/test_export.py | 9345 | 5f1e0973a85674e83e77dc31a0d4a07f099e5039d15cc7f7ca878c854690a2f5 | REVIEW_PACK_09.md |
| tests/oracle/reference_panel.py | 8076 | 8a8632da75fefcee90c6353f8c17cf6c718002c2e154d4582dde5de498bc1aa7 | REVIEW_PACK_09.md |
| tests/test_smoke.py | 121 | 4f95b3e7f8e2208691d244e41617860760e92c39a4a478b6776d35d30dcefa41 | REVIEW_PACK_09.md |
| tests/ui/test_app.py | 8522 | 8b6e9e7ea7bcaa23b7d304078fbc2cfb0b164ea609c1c2cbb454c84175165162 | REVIEW_PACK_09.md |

Binary files (screenshots) are listed with hashes; verify via SHA256SUMS. Text source is reproduced verbatim in the REVIEW_PACK files above.
