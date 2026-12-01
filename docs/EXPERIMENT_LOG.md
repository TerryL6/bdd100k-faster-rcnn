# Experiment Log

Last updated: 2026-11-30. Metrics are COCO bbox values on the full 1,000-image validation split, on a 0-1 scale. "Best" is the epoch with the highest validation mAP (IoU 0.50:0.95); ties keep the earlier epoch. Railway `train` has no validation objects, so its AP is `Not evaluable` and excluded from means. The trainer did not log start/end times, durations or peak memory, so training durations are `Not measured`. Test evaluation of this repository's Faster R-CNN: `Not evaluated`.

## Common Setup

Every run below started from Torchvision `fasterrcnn_resnet50_fpn` with `FasterRCNN_ResNet50_FPN_Weights.COCO_V1` and a new 11-class head (background 0, dataset category IDs 1-10). Each epoch trains on all 7,000 training images (3,500 updates) and then evaluates all 1,000 validation images.

- Recipe: SGD with constant LR 0.005, momentum 0.9, weight decay 0.0005; batch size 2 for training and validation; seed 42; workers 0; `cuda:0` (RTX 5070); float32; no scheduler, warmup or AMP.
- Model defaults kept: FrozenBatchNorm2d, trainable backbone stages `layer2`-`layer4`, inference score threshold 0.05, NMS IoU 0.5, at most 100 detections per image.
- Input: Torchvision default aspect-preserving resize (short edge 800, long edge at most 1333, padding to multiples of 32), unless a run states otherwise.
- Scoring: shared `evaluate_team.py` (pycocotools COCOeval, IoU 0.50:0.05:0.95, 101 recall points, maxDets 1/10/100), with original image and category IDs.
- Environment: Python 3.13.15, Torch 2.14.0+cu130, Torchvision 0.29.0+cu130, CUDA 13.0, pycocotools 2.0.11.

The user launched every run manually. Each setting has a single run, so differences are observations, not statistically tested effects. The trainer did not record executed source/runtime/data hashes. Saved checkpoints hold 295 model-state tensors and 72 SGD momentum buffers. Across the six runs, 41 full validation passes ran during training (1 + 5 + 10 + 10 + 5 new continuation epochs + 10).

## Summary

| # | Run (`outputs/training/`) | Difference from the common setup | Epochs / updates | Best epoch: mAP / AP50 / AP75 | Latest epoch: mAP |
|---:|---|---|---|---|---|
| 1 | `20261020_155352_056862` | One epoch | 1 / 3,500 | 1: 0.20033579847015223 / 0.422389717269082 / 0.1666071423344876 | 1 (same) |
| 2 | `20261020_182545_580059` | Five epochs; the reference model | 5 / 17,500 | 4: 0.25544452083836444 / 0.5170826995660548 / 0.21488694482832407 | 5: 0.23822375438048712 |
| 3 | `20261021_002448_944703` | Fixed 640x640 canvas | 10 / 35,000 | 4: 0.17773109411680846 / 0.3619035810493331 / 0.15257382817657714 | 10: 0.17702375663177553 |
| 4 | `20261021_022856_226381` | Ten epochs | 10 / 35,000 | 7: 0.2519508348597597 / 0.5155850158288147 / 0.2030129302252958 | 10: 0.24015201202561187 |
| 5 | `20261021_legacy5_to_epoch10` | Continues run 2 from epoch 5 | 10 / 35,000 (5 / 17,500 new) | 4 (inherited from run 2) | 10: 0.24465600637621113 |
| 6 | `20261108_aug_flip_bc_10ep` | Ten epochs with training augmentation | 10 / 35,000 | 8: 0.2565383097396621 / 0.5092643787078364 / 0.22867297271462705 | 10: 0.23906873377249918 |

The highest observed validation mAP is run 6, epoch 8: 0.1093788901297632 percentage points above the run 2 reference. No final model has been selected.

## Runs

### Run 1: one epoch (2026-10-20)

The first complete train/validation pass. Image-weighted mean losses: classifier 0.3028968423924276, box regression 0.444215459299939, RPN objectness 0.07495462468772063, RPN box 0.17396516367952738, total 0.9960320900596146. Full metrics are in [Detailed Metrics](#detailed-metrics). It was not used as a starting point for later runs.

### Run 2: five epochs, the reference (2026-10-20)

| Epoch | Step | Classifier | Box reg. | RPN obj. | RPN box | Total loss | mAP | AP50 | AP75 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3500 | 0.30418116176767007 | 0.4446390875152179 | 0.07661206300636487 | 0.17457908455508628 | 1.0000113968443392 | 0.1834592123086974 | 0.3979016050818286 | 0.1465550345797109 |
| 2 | 7000 | 0.26581182139686177 | 0.41452829025472915 | 0.05925446503529591 | 0.15908452140193965 | 0.8986790980888265 | 0.22445889409023706 | 0.4664552216111791 | 0.1828126828849158 |
| 3 | 10500 | 0.2510080945725952 | 0.401666601815394 | 0.05081439554518355 | 0.1521499016525756 | 0.8556389935857484 | 0.23896501467662432 | 0.49930742495009356 | 0.1896600548267454 |
| 4 | 14000 | 0.24190184214924063 | 0.3925883290384497 | 0.04686770626955799 | 0.14839652752596885 | 0.8297544049832172 | 0.25544452083836444 | 0.5170826995660548 | 0.21488694482832407 |
| 5 | 17500 | 0.23654089846994195 | 0.3886951625176838 | 0.044389868071968 | 0.14563250353892468 | 0.8152584325985185 | 0.23822375438048712 | 0.5023644463985995 | 0.19519708766194233 |

Best is epoch 4 / step 14,000 (`best.pth`); `latest.pth` and the run's `validation.json`/`predictions.json` are epoch 5. Training loss fell every epoch while validation mAP peaked at epoch 4. The epoch-4 details were overwritten during training and were measured later by a separate [checkpoint evaluation](#checkpoint-evaluations).

### Run 3: fixed 640x640 canvas (2026-10-21)

Aspect-preserving resize so the long edge is 640, content at the top left, right/bottom zero padding (in normalized space) to a 640x640 canvas, and ROI pooling scales taken from the canvas. A 720x1280 image becomes 360x640 content plus 280 rows of padding. The size was chosen to match the teammates' nominal 640 input.

| Epoch | Step | Total loss | mAP | AP50 | AP75 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3500 | 1.0828485061348017 | 0.11758046687581661 | 0.264503422035083 | 0.09627534727274363 |
| 2 | 7000 | 0.9590682450990592 | 0.148037401056455 | 0.31199640469346507 | 0.12314215361056938 |
| 3 | 10500 | 0.912056720873607 | 0.15872083492055766 | 0.33375560403834387 | 0.12963764592723348 |
| 4 | 14000 | 0.8848807721981513 | 0.17773109411680846 | 0.3619035810493331 | 0.15257382817657714 |
| 5 | 17500 | 0.8632093523663602 | 0.15999417439059063 | 0.33556640872907517 | 0.13625735523200688 |
| 6 | 21000 | 0.8456400707735281 | 0.16107028785650454 | 0.346054787012798 | 0.1340221030900302 |
| 7 | 24500 | 0.8310740645942943 | 0.16890162265567157 | 0.3537080332202199 | 0.14718643561720532 |
| 8 | 28000 | 0.8259068590121876 | 0.1644112879079097 | 0.35038669675249795 | 0.14523736435663695 |
| 9 | 31500 | 0.8080166099937632 | 0.17554160644711256 | 0.3739437412203296 | 0.14472928176358896 |
| 10 | 35000 | 0.7986755262462955 | 0.17702375663177553 | 0.37214856773506766 | 0.14525713983837651 |

- The best is 7.7713426721555985 percentage points (0.07771342672155598 absolute, about 30.42% relative) below run 2; epoch 10 is 0.0007073374850329328 below this run's best. The epoch-10 predictions use categories 1-5 and 7-10.
- A bounded diagnosis (code review plus synthetic geometry, ROI-pooling and anchor-stride checks, without running the real detector) found no clear pipeline error. Comparing run 2's epoch-5 report with this run's epoch-10 report, AP small/medium/large changed by -4.612826706457051 / -8.996767983784723 / -1.6581967627164906 percentage points, all nine evaluable class APs fell, and large-object AR rose. The 640 content has about 23% of the pixel area of 800/1333 content, and 43.75% of the canvas is padding. These are hypotheses, not established causes, and the budgets also differ (ten versus five epochs).
- After seeing this result the user restored the default input rule; see [Project Context](PROJECT_CONTEXT.md#decisions). The epoch-4 details were overwritten during training. Evaluating this run's checkpoints needs the code at Git tag `pre-cleanup`.

### Run 4: ten epochs (2026-10-21)

| Epoch | Step | Total loss | mAP | AP50 | AP75 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3500 | 0.9971091929755307 | 0.195144981849982 | 0.40668205491776194 | 0.1646870359604207 |
| 2 | 7000 | 0.8961587963152144 | 0.23389168976056873 | 0.47181043534958367 | 0.19798646216993845 |
| 3 | 10500 | 0.8561116008582924 | 0.23765010969605666 | 0.49473986268077863 | 0.19038821601933834 |
| 4 | 14000 | 0.8299073457889524 | 0.25137010647794716 | 0.5140678430977413 | 0.2095660880006186 |
| 5 | 17500 | 0.8157637486882242 | 0.23506753835948324 | 0.49805800364121766 | 0.18322952429708936 |
| 6 | 21000 | 0.7978298019894532 | 0.233550760030251 | 0.4816063646324043 | 0.19753675665999915 |
| 7 | 24500 | 0.7881503465442387 | 0.2519508348597597 | 0.5155850158288147 | 0.2030129302252958 |
| 8 | 28000 | 0.7736049120045666 | 0.2416734699434145 | 0.4823699226553351 | 0.21798809906720185 |
| 9 | 31500 | 0.7603901787392928 | 0.24587131019345576 | 0.4962756341000956 | 0.21592809220434162 |
| 10 | 35000 | 0.7528044606677057 | 0.24015201202561187 | 0.4924967102524228 | 0.20027806460803751 |

The best (epoch 7) is 0.34936859786047214 percentage points (0.0034936859786047214 absolute, about 1.37% relative) below run 2 and far above run 3. Epoch 7 slightly exceeded epoch 4; otherwise validation fluctuated without sustained gains while training loss kept falling. The epoch-7 details were overwritten during training.

### Run 5: continuation of run 2 (2026-10-21)

Restored run 2's `latest.pth` (epoch 5 / step 17,500, with model, SGD momentum, history and RNG state) in a new directory and trained epochs 6-10. A one-time CPU tool, removed in the cleanup, added the two settings the old checkpoints lacked from saved evidence without changing any state; run 2's own files were left unchanged. Rows 1-5 are inherited from run 2.

| Epoch | Step | Total loss | mAP | AP50 | AP75 |
|---:|---:|---:|---:|---:|---:|
| 6 | 21000 | 0.798129555279123 | 0.24640704578621095 | 0.4934787846772891 | 0.20326056738294865 |
| 7 | 24500 | 0.7855951697832373 | 0.24794138977720387 | 0.5145997757231647 | 0.20912144855064338 |
| 8 | 28000 | 0.7721615708709828 | 0.24324549105981796 | 0.49338598968937986 | 0.20293218049444656 |
| 9 | 31500 | 0.7651760260863895 | 0.22546045840518608 | 0.4686647231198381 | 0.18345379593799194 |
| 10 | 35000 | 0.7575437616668641 | 0.24465600637621113 | 0.4986412390330815 | 0.20920142467848557 |

No new epoch beat the inherited epoch-4 best; the best new epoch (7) is 0.7503131061160573 percentage points lower. Training loss fell about 7.08% from epoch 5 (0.8152584325985185) to epoch 10, while validation stayed on a plateau under the constant learning rate. This is not proof of convergence or of a performance ceiling. The epoch-10 report has 60,067 predictions.

### Run 6: training augmentation (2026-11-08)

Fresh COCO_V1 initialization. Training images only: horizontal flip with probability 0.5 (boxes become `x1' = W - x2`, `x2' = W - x1`; labels, IDs and areas unchanged), then independently with probability 0.5 a ColorJitter with brightness and contrast factors in [0.9, 1.1] in random order (no saturation or hue). Validation is not augmented. This tests one combined policy, not each component separately.

| Epoch | Step | Total loss | mAP | AP50 | AP75 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3500 | 1.0057919824408101 | 0.19035135427574104 | 0.4006121005511783 | 0.16145542868031768 |
| 2 | 7000 | 0.9113225013258468 | 0.22466233166316715 | 0.4571338103556213 | 0.19262679422279935 |
| 3 | 10500 | 0.8788380169285728 | 0.22907788843107285 | 0.47134448587063615 | 0.19517410119186507 |
| 4 | 14000 | 0.8633091682810335 | 0.23580031324906106 | 0.4722106835078441 | 0.2087093147206556 |
| 5 | 17500 | 0.8497966724115291 | 0.23780434107387172 | 0.47933041016191613 | 0.20877279960737513 |
| 6 | 21000 | 0.8423282443161255 | 0.2475263100636911 | 0.5005896086717546 | 0.21933305956124816 |
| 7 | 24500 | 0.8344204291920843 | 0.24810453801114873 | 0.49979656693491775 | 0.2110401344691572 |
| 8 | 28000 | 0.8276058047827599 | 0.2565383097396621 | 0.5092643787078364 | 0.22867297271462705 |
| 9 | 31500 | 0.8237984148946458 | 0.23191659102923673 | 0.47943725335888143 | 0.19566221744195741 |
| 10 | 35000 | 0.8223734534937622 | 0.23906873377249918 | 0.48519332201008036 | 0.2081420344137761 |

- Against run 2, the best mAP is +0.1093788901297632 percentage points (+0.001093788901297632 absolute, +0.42819039441826195% relative), AP50 is -0.781832085821843 points and AP75 is +1.3786027886302983 points. Against run 4 it is +0.45874748799023535 points. Run 2 had a five-epoch budget, so run 4 is the closer match. One run each: not an established, repeatable gain.
- Epoch 10 is 1.7469575967162894 points below epoch 8, although training loss kept falling. Augmented and unaugmented training losses are not directly comparable.
- Epoch-8 per-class/size/recall details and predictions were overwritten during training, and no condition analysis was run: `Not measured`. They can now be produced with `python -m src.evaluate --checkpoint outputs/training/20261108_aug_flip_bc_10ep/best.pth --subsets`.

## Detailed Metrics

Summary metrics for every evaluation with full details on record. Run 2 epoch 4 comes from the checkpoint evaluation below; the other columns are the latest epoch of a run. Recall values for run 6, epoch 10, are in that run's `validation.json`.

| Metric | Run 1, epoch 1 | Run 2, epoch 4 (reference) | Run 2, epoch 5 | Run 3, epoch 10 | Run 4, epoch 10 | Run 6, epoch 10 |
|---|---:|---:|---:|---:|---:|---:|
| mAP | 0.20033579847015223 | 0.25544452083836444 | 0.23822375438048712 | 0.17702375663177553 | 0.24015201202561187 | 0.23906873377249918 |
| AP50 | 0.422389717269082 | 0.5170826995660548 | 0.5023644463985995 | 0.37214856773506766 | 0.4924967102524228 | 0.48519332201008036 |
| AP75 | 0.1666071423344876 | 0.21488694482832407 | 0.19519708766194233 | 0.14525713983837651 | 0.20027806460803751 | 0.2081420344137761 |
| AP small | 0.09148089005032771 | 0.10212307453157807 | 0.09862201757907721 | 0.0524937505145067 | 0.09581938387065826 | 0.10343959938730457 |
| AP medium | 0.24903162551375516 | 0.29971580854025076 | 0.28406951040373796 | 0.19410183056589073 | 0.28606043272792203 | 0.28489746968889956 |
| AP large | 0.37799573736071296 | 0.4520452156300116 | 0.42116857076006453 | 0.4045866031328996 | 0.4255061936776634 | 0.4238909887003261 |
| AR max 1 | 0.15513353280535255 | 0.1976618281798444 | 0.1786465744578652 | 0.15524041432313265 | 0.1825208029621535 | - |
| AR max 10 | 0.3107474782692513 | 0.3727919952948325 | 0.3414586028042812 | 0.27884967516789716 | 0.35237557369223627 | - |
| AR max 100 | 0.3343225680473746 | 0.3937052480806767 | 0.3633652647477816 | 0.29317983022421173 | 0.37332992290560874 | - |
| AR small | 0.17267628872641438 | 0.21973632502911689 | 0.1987752951880332 | 0.12122189507793019 | 0.18877485464013857 | - |
| AR medium | 0.38156113858606416 | 0.4553823602648104 | 0.40825719486511186 | 0.31933999352536196 | 0.4305536493201595 | - |
| AR large | 0.5324282186768101 | 0.5825670098195601 | 0.5474731114931933 | 0.5581966653726094 | 0.5666718598635181 | - |
| Predictions | 79,745 | 69,740 | 75,689 | 64,422 | 61,137 | 62,112 |

Per-class AP (IoU 0.50:0.95). Ground-truth counts are fixed by the validation split.

| Class | GT objects | Run 1, epoch 1 | Run 2, epoch 4 | Run 2, epoch 5 | Run 3, epoch 10 | Run 4, epoch 10 |
|---|---:|---:|---:|---:|---:|---:|
| person | 1280 | 0.26663664898545664 | 0.26162975568698393 | 0.24985695502667887 | 0.1415420476455141 | 0.23648955689577647 |
| rider | 62 | 0.11392742159766159 | 0.18816896139953834 | 0.20892616420479454 | 0.15975130825584433 | 0.15216148281496825 |
| car | 10236 | 0.3811753918084215 | 0.3995860568769023 | 0.40691916392184907 | 0.3242483577871314 | 0.40450197430887525 |
| truck | 401 | 0.23143242115775386 | 0.2994089211816448 | 0.23370844839239713 | 0.2295652149617582 | 0.2885852694575507 |
| bus | 165 | 0.23446348293731523 | 0.3261248658081758 | 0.2749283524874503 | 0.22386071055812987 | 0.2923567531505868 |
| train | 0 | Not evaluable | Not evaluable | Not evaluable | Not evaluable | Not evaluable |
| motor | 49 | 0.07262031204085541 | 0.18899541781677173 | 0.15189792641900268 | 0.12133547681274046 | 0.1865043535187716 |
| bike | 88 | 0.09006252522835757 | 0.14897916397364688 | 0.1483799609689954 | 0.08145846914857677 | 0.10734677109256865 |
| traffic light | 2714 | 0.1596092000774494 | 0.19934061475291942 | 0.185862364245379 | 0.1155826971389361 | 0.19977980581088847 |
| traffic sign | 3470 | 0.25309478239809885 | 0.28676693004869663 | 0.2835344537578371 | 0.19586952737734856 | 0.2936421411805211 |

Per-class AP50 / AP75 where recorded (railway `train` is `Not evaluable` throughout):

| Class | Run 1, epoch 1 | Run 2, epoch 4 | Run 2, epoch 5 |
|---|---|---|---|
| person | 0.5731135164193837 / 0.20694134354106955 | 0.5697021142370196 / 0.1995665096617672 | 0.5802896305643392 / 0.17790428670672098 |
| rider | 0.2638216708051609 / 0.08163758209849026 | 0.42944667217600363 / 0.08249865325103614 | 0.43702790616944936 / 0.16852227632557978 |
| car | 0.7176989915620244 / 0.36632522669009254 | 0.746181864557703 / 0.38456690163235085 | 0.7395005022948862 / 0.39526004063791 |
| truck | 0.3743771601446463 / 0.25203631135556726 | 0.4781546329502396 / 0.3413443346892391 | 0.3931502729018184 / 0.24815073772589744 |
| bus | 0.39611744666380083 / 0.24844835288290287 | 0.5058314370469795 / 0.3459446473405646 | 0.4501454154913736 / 0.3138924634050609 |
| motor | 0.21384151355187128 / 0.012820879352372925 | 0.41156864479420485 / 0.1271567946336326 | 0.42986468279942647 / 0.03943212503068489 |
| bike | 0.22612786682130778 / 0.07806709309663346 | 0.3731773748353604 / 0.11373008108230849 | 0.3329491887173545 / 0.1172264780962685 |
| traffic light | 0.48446419995949364 / 0.05657871266731679 | 0.5545239902510318 / 0.09174982080887528 | 0.5718299767464834 / 0.060904595890513745 |
| traffic sign | 0.551945089494049 / 0.19660877932594242 | 0.5851575652459506 / 0.24742476035514221 | 0.5865224419022649 / 0.23548078513884446 |

## Checkpoint Evaluations

- **Run 2 epoch 4, 2026-10-21** (`outputs/evaluation/20261021_143617_089705_epoch4_best/`): one validation pass of run 2's `best.pth` (SHA-256 `53945d6e5bfddaff18db0c4dce07a300b56369172f5ebf8d9e028add1b992577`) with zero training updates. It reproduced mAP/AP50/AP75 exactly and supplied the epoch-4 details above: 69,740 predictions over all 1,000 validation IDs (SHA-256 `1b34257f6146e9bb8f71dcd9d89464cf6550c41fa1a3d5f28e48bf1129b66fd1`). The run lasted from 14:38:14.501436 to 14:39:07.408354 EDT; the timed evaluation part took 48.30145260000427 seconds.
- **Cleaned-code re-evaluation, 2026-11-30** (`outputs/evaluation/20261130_225053_20261020_182545_580059_best/`): `python -m src.evaluate --checkpoint outputs/training/20261020_182545_580059/best.pth --subsets`, about 75 seconds end to end. All 12 summary metrics, the per-class AP/AP50/AP75 and the condition summary equal the October results exactly, and `predictions.json` is byte-identical to the October file.

## Condition Analysis of the Reference Model (2026-10-21)

CPU rescoring of the 69,740 run 2 epoch-4 predictions with the shared evaluator, on full validation and the five supplied subsets; stored in `outputs/condition_evaluation/20261021_150421_745134_epoch4_best/`. Its PNG/SVG chart was drawn from the saved scores with the global Python 3.13.15 and Matplotlib 3.11.1; scoring used `.venv`. `mAP_major4` is the mean AP of person, car, traffic light and traffic sign, which are present in every group. The change is `100 * (condition - clear daytime) / clear daytime`.

| Group | Images | Objects | mAP | AP50 | AP75 | mAP_major4 | Major4 change (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All validation | 1000 | 18465 | 0.25544452083836444 | 0.5170826995660548 | 0.21488694482832407 | 0.28683083934137554 | Not applicable |
| Clear daytime | 176 | 3241 | 0.269463993514914 | 0.5185911525194086 | 0.24650926006106072 | 0.3086260885631411 | 0.0 |
| Night | 394 | 6537 | 0.20234182541395665 | 0.42173528567248697 | 0.1707978524463961 | 0.2585759013291709 | -16.21709540725704 |
| Dawn/dusk | 77 | 1499 | 0.3465381879162519 | 0.6649684582948654 | 0.33356677863289197 | 0.29275571040379544 | -5.14226721183319 |
| Rainy | 74 | 1311 | 0.2402295611832099 | 0.47408615856544195 | 0.2044149687686326 | 0.25629448705025454 | -16.956311683346293 |
| Overcast | 124 | 2604 | 0.3528917197786707 | 0.6965448123309865 | 0.2962157552557163 | 0.3185423722506894 | 3.21304129981854 |

- In percentage points, major4 falls by 5.00501872339702 at night and 5.233160151288657 in rain. Standard mAP changes relative to clear daytime are -24.90951285379891% (night), +28.602780429390492% (dawn/dusk), -10.849105273905947% (rainy) and +30.960621185605337% (overcast).
- By class: person AP falls 27.35% at night and 24.91% in rain; traffic-light AP falls 26.48% and 28.84%; traffic-sign AP rises 3.06% at night.
- Rare classes weigh very differently across groups; for example, dawn/dusk bike AP is 0.502 from only two objects. The higher standard mAP for dawn/dusk and overcast therefore does not mean those conditions are easier. Subsets overlap: 29 of the 74 rainy images (39.19%) are also night images. No confidence intervals were computed. These are descriptive differences, not causal effects of weather.
- The shared evaluator's `mAP_drop_vs_clear_daytime` keeps its original definition (clear daytime minus subset, on the 0-1 scale).

## Prediction Handoff (2026-11-07)

`outputs/handoff/20261107_epoch4_validation/` packages an exact copy of the run 2 epoch-4 predictions as `prediction_val.json` (69,740 rows; same SHA-256 as above), with its inference settings and a ZIP, for the team's comparison. 115 of the 1,000 images reach the 100-detection cap; no 300-detection export was produced. The assistant did not send the package anywhere.

## Appendix: Development Checks

Plumbing checks run with code that the 2026-11-30 cleanup removed or replaced. They are not model experiments or performance results.

| Date | Check | Measured values |
|---|---|---|
| 2026-10-19 | Data loading, four samples per split | Train image:objects 2001:12, 4334:6, 6667:32, 9000:9; validation 9001:17, 9334:25, 9667:17, 10000:6 (124 boxes). Pixel, box and ID comparisons passed; all 30,071 dataset files were unchanged. |
| 2026-10-19 | Model integration: one two-image batch, no optimizer step (finished 2026-10-19T23:42:42.320262-04:00) | Losses: classifier 2.728191375732422, box 0.9853302240371704, objectness 0.05408589169383049, RPN box 0.020394030958414078, total 3.788001537322998. 72 finite, nonzero gradient tensors; peak allocated CUDA memory 2230.14453125 MiB. A 720x1280 image became 749x1333 content in a 768x1344 batch; each validation image returned 100 detections. |
| 2026-10-20 | Three SGD steps (LR 0.001, seed 0) with a checkpoint reload before step 3 | Images 2001-2006. Step losses (classifier / box / objectness / RPN box / total): 2.6997947692871094 / 0.997239887714386 / 0.06843404471874237 / 0.28850966691970825 / 4.053978443145752; 2.435701608657837 / 0.9851020574569702 / 0.05786222219467163 / 0.1101890504360199 / 3.5888547897338867; 2.1695380210876465 / 0.8970697522163391 / 0.4663691520690918 / 0.173049196600914 / 3.706026077270508. 72 changed parameter tensors per step. 01:29:30.550530 to 01:29:41.581063 EDT (11.0297621 seconds); peak 2391.22021484375 MiB; checkpoints 330,439,684 and 330,436,364 bytes. |
| 2026-10-20 | Epoch driver: three training and two validation images, one save/resume | Total losses 3.8761606216430664, 2.7137603759765625, 2.115657091140747, 2.2384190559387207. 14:18:00.458919 to 14:18:09.262285 EDT (8.7646532 seconds) and 14:18:39.217256 to 14:18:42.369360 EDT (2.9578616 seconds); 200 then 15 validation detections; checkpoints 330,444,034 and 330,444,162 bytes. |
| 2026-10-20 | Readability refactor, same scope | Mean sample-pass losses 3.4875135086476803 and 2.1554824989289045; 14:47:36.750882 to 14:47:40.161279 EDT (about 3.410397 seconds). |
| 2026-10-20 | Shared evaluator integration | On archived predictions for two validation images (200 detections), all 12 metrics matched the earlier COCOeval report within 1e-14. |

Synthetic test suite size by stage: 14 (epoch driver), 9 (readability refactor), 18 (shared evaluator), 32 (640 preparation), 34 (default-input restoration), 41 (continuation preparation), 34 targeted tests (augmentation preparation); 32 after the 2026-11-30 cleanup.

## Template for a Future Run

```text
Run ID and status (Completed / Failed / Interrupted):
Command and differences from the common setup:
Start/end time and duration (or Not measured):
Best epoch and per-epoch mAP / AP50 / AP75 (from history.csv):
Best-epoch details (best_validation.json): size AP, recall, per-class AP:
Condition results (python -m src.evaluate --subsets), if run:
Observations, limitations and next decision:
Final test evaluation: Not evaluated (until the model is fixed)
```
