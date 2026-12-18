# Demo input

All seven files are real recordings from test-split subjects of the training data's own split (people whose recordings the weights never trained on). Each is 5.12 s at 50 Hz, which is three overlapping 2.56 s windows at a 1.28 s hop. Columns: `ax,ay,az,gx,gy,gz`: body acceleration in g (gravity removed) and angular rate in rad/s, phone axes.

Six files are one person, KU-HAR test subject 1004, one file per activity. `walking_hhar.csv` is a second corpus and a second person: HHAR test user `h`, carrying a Nexus 4 phone.

| file | activity | corpus, subject | demo answer |
| --- | --- | --- | --- |
| `walking.csv` (default) | walking | KU-HAR, 1004 | `walking_downstairs` on 2 of 3 windows; the third reads `walking` |
| `upstairs.csv` | walking upstairs | KU-HAR, 1004 | `walking_upstairs` |
| `downstairs.csv` | walking downstairs | KU-HAR, 1004 | `walking_downstairs` on 2 of 3 windows; the middle one reads `standing` |
| `sitting.csv` | sitting | KU-HAR, 1004 | `standing` on all 3 windows |
| `standing.csv` | standing | KU-HAR, 1004 | one window each of `laying`, `sitting` and `standing`; the tie goes to `laying` |
| `laying.csv` | laying | KU-HAR, 1004 | `laying` |
| `walking_hhar.csv` | walking | HHAR, user h (Nexus 4) | `walking` |

Every window is a separate classification, so a file can be right on some windows and wrong on others, and the demo reports the activity most windows give. Four of the seven files come back as their own activity. The three that do not are the model's known weak cases: the static postures (sitting, standing, laying) separate poorly once gravity is removed, and some level KU-HAR walking reads as stair descent.

`python/demo.py` standardises each window per channel before inference, which is how the weights were trained. That also makes it indifferent to whether your own data is logged in g or m/s2, but not to the channel order.

The vocabulary is these six activities only.

## Sources and licences

- KU-HAR v5: N. Sikder and A.-A. Nahid, "KU-HAR: An open dataset for heterogeneous human activity recognition", Pattern Recognition Letters 146 (2021). Mendeley Data, <https://data.mendeley.com/datasets/45f952y38r/5>, licensed CC BY 4.0. The six KU-HAR files are cut from subject 1004's recordings (the release's accelerometer channels carry no gravity), resampled from 100 Hz to 50 Hz and converted to g and rad/s.
- HHAR: A. Stisen et al., "Smart Devices are Different: Assessing and Mitigating Mobile Sensing Heterogeneities for Activity Recognition", ACM SenSys 2015. UCI Machine Learning Repository, <https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition>, licensed CC BY 4.0. `walking_hhar.csv` is cut from user `h`'s walking recording on the Nexus 4 (waist), resampled from about 200 Hz to 50 Hz, with gravity removed by a 0.3 Hz high-pass and converted to g and rad/s.

Only these windows are redistributed here.
