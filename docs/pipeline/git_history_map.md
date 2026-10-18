# Git history map (2026-10-18)

On 2026-10-18, before the first push to GitHub, the 12 local commits were rewritten with `git filter-branch --msg-filter`.
The rewrite only removed the co-author/session trailer lines from the commit messages. File contents are unchanged: every rewritten commit has the same tree hash as the original.
Run metadata in results/ (`git_commit` fields) and the notes in TASKS.md, RUNS.md and HANDOFF.md cite the OLD hashes. Use this table to find the matching new commit.

| old commit | new commit | tree (identical) | subject |
|---|---|---|---|
| ced369abc062fb289ece85eaf9eb246a6c409298 | a9a8aced7bc2fe54ac1af1a2adf4174042eebeb7 | b5fc607c0ddeffb4569d173bdf5e3d08727bfe42 | P2-8: hollow markers for small-n contrasts; regenerated figures |
| b58cd86b5eabbadf89eeaa2503e1f95b840d89b1 | 3d0af0e1cfc45e3f9f6ded72827fa86ef8d50043 | ae60f18a60ca4bce9c27d3829bd2d70832d99b14 | R6 done (internvl RQ1); RQ1 analyses for qwen and internvl, R1.5 resolution, H9 table, RQ1 figures, RESULTS rows |
| 5e81959051472b997a5c21a1c34a6cb60a338bed | cc9e6bea66b91bb6e94ccaabdc624cbb779dc06f | fe34c65438812d0f2e943c46dcb9557b3a072867 | R4 done: qwen RQ1 on pope_full_9000 (63,000 rows) |
| 4eb626c70ad647af1675bcd17bae121586981260 | 120171520cc7e9e017e66bb8cb9730ef05173b6b | 8a01cc8859e29769e353d6ee199140ea327615f5 | Phase 2: RQ2 runner, attention multi-GPU fix, RQ2 analysis, RQ1+RQ2 figures, Kaggle RQ2 bundle tooling |
| dca44da9a25b8ca5720a0595dfa4ab259aa1455c | 00065a1944c49932d966b4e59631c079442c83b4 | 104c07feef835d340a1ffdb2f574011aaff30ae9 | P2-3a: shared pope_rq2_300 builder (union of FPs across models) |
| 1573004d4eed08e0e81334b431ce4466233e7e6c | dbfc18ac6e048994151a39010b1832e38a9cb7b7 | 4ca6236a76f9600862d0aefca54fc35d83878f84 | P1-9: per-question fp32 fallback + memory guard; P2-1: attention capture and knockout |
| e5690610e52d8161e97a6ffd34f1a82cee1e98c9 | 11df219d6b695afb2ad28d9713a7027e31a92fae | eafb272d758ac8d808924162338fc1dbc0154be9 | P1-4: LF-only .sh in Kaggle bundle, gitattributes eol rule; pipeline state |
| 74c82d1a1ae442b1f49023058b57db37e6950328 | 90f72f8a5a53baf7b0a60793a12941e95cebead4 | d1952bfa730ec1ec57c2bad3426ee85b493ec72a | Phase 1: llava loader + device-map + Kaggle bundle (P1-4, check pending), git state at run start (P1-8), R4 partial rows |
| 741a5272567416e0888b279663d8097a6ef630ae | a0259637cba37b884ad407e75ce3f6f96c390970 | d564f7b9fb8ca04f3dd4ffdab42af9a864907e2d | Phase 1 (paused): llava loader, joint cluster CI, baseline table, partial R4 rows, resume notes |
| 8b759a802841af1e1f5ed75f17f268d01a5ef41f | 263a00c470efbaa1e853de614c36af6046fc9e01 | 60461d9c9e590f65af83586ccb30d2306c30d8aa | Phase 1: internvl loader, R5 native-resolution rows, pipeline state |
| f9dfc0c9c3af23f64d4fc54b73cb1d28094a53c8 | f033bff434fef37da395bfc4ea0b8de8e1a3c3ec | 65ecc64e408d3ae0b446b5093e59afb3af7e8127 | Phase 1: RQ1 conditions, run_rq1, native mode, RQ1 analysis, published POPE refs |
| f4882b39c8a816651a85fd61c6fcd3fdb820866a | ba7f9b2949e168e0341297b82337e4d2d3a6872b | 4afd328037205d3a5426f672e8099bd4c831c3e9 | Phase 0 harness, manifests and results |
