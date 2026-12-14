# Machine Learning: EEG Clustering

โปรเจกต์นี้ศึกษาการจัดกลุ่มข้อมูลสัญญาณคลื่นไฟฟ้าสมอง (EEG) ด้วยอัลกอริทึม K-Means ตั้งแต่การดาวน์โหลดและเตรียมข้อมูล การสกัดคุณลักษณะจากสัญญาณ ไปจนถึงการประเมินผลและสร้างกราฟสรุป

## ภาพรวม

ขั้นตอนการทำงานหลักประกอบด้วย

1. ดาวน์โหลดชุดข้อมูล EEG จาก Kaggle และรวมข้อมูลสัญญาณเป็นตาราง
2. กรองสัญญาณและสกัดคุณลักษณะ เช่น ค่าสถิติของสัญญาณและพลังงานในย่านความถี่ Delta, Theta, Alpha, Beta และ Gamma
3. ปรับสเกลคุณลักษณะและจัดกลุ่มด้วย K-Means พร้อมเปรียบเทียบค่า `k` ด้วย Elbow method และ Silhouette score
4. ประเมินผลการจัดกลุ่มและสร้างกราฟเพื่อช่วยวิเคราะห์ผลลัพธ์


## โครงสร้างโปรเจกต์

    .
    ├── figures/             # กราฟผลการวิเคราะห์ (PNG)
    ├── results/             # ตารางข้อมูลและผลการวิเคราะห์ (CSV)
    ├── load_data.py         # ดาวน์โหลดและเตรียมข้อมูล EEG ดิบ
    ├── preprocess.py        # กรองสัญญาณและสกัดคุณลักษณะ
    ├── k_mean.py            # จัดกลุ่มด้วย K-Means และวิเคราะห์ค่า k
    ├── evaluation.py        # ประเมินผลการจัดกลุ่ม
    ├── tune_kmean.py        # ทดลองปรับพารามิเตอร์ของ K-Means
    ├── plot_result.py       # สร้างกราฟจากผลการวิเคราะห์
    ├── k_cluster_run.py     # เรียกใช้ขั้นตอนการทำงานทั้งหมดตามลำดับ
    └── requirements.txt     # ไลบรารี Python ที่จำเป็น

## การติดตั้งและเริ่มใช้งาน

ต้องติดตั้ง Python และ pip ก่อน จากโฟลเดอร์หลักของโปรเจกต์ให้ติดตั้งไลบรารีดังนี้

    pip install -r requirements.txt
    pip install kagglehub

จากนั้นเรียกใช้ pipeline:

    python k_cluster_run.py

หรือรันแต่ละขั้นตอนแยกกันตามลำดับ:

    python load_data.py
    python preprocess.py
    python k_mean.py
    python evaluation.py
    python tune_kmean.py
    python plot_result.py

`load_data.py` ใช้ `kagglehub` ดาวน์โหลดชุดข้อมูล [samnikolas/eeg-dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) อัตโนมัติ การดาวน์โหลดอาจต้องตั้งค่าบัญชี Kaggle และยอมรับเงื่อนไขการใช้งานชุดข้อมูลก่อน

## ภาพประกอบ

ตัวอย่างสัญญาณดิบจากชุดข้อมูล EEG:

![ตัวอย่างสัญญาณ EEG](figures/1_raw_signal.png)

การกระจายของคุณลักษณะที่สกัดจากสัญญาณ:

![การกระจายของคุณลักษณะ EEG](figures/2_feature_boxplot.png)

ผล Elbow method และ Silhouette score สำหรับเปรียบเทียบจำนวนกลุ่ม:

![Elbow method และ Silhouette score](figures/3_elbow.png)

## ไฟล์ผลลัพธ์

สคริปต์จะสร้างไฟล์ข้อมูลและผลการวิเคราะห์ใน `results/` เช่น

- `eeg_raw.csv` — ข้อมูลสัญญาณดิบที่รวบรวมแล้ว
- `eeg_features.csv` — คุณลักษณะที่สกัดจากสัญญาณ
- `elbow_result.csv` และ `cluster_result.csv` — ผลการเลือกจำนวนกลุ่มและผลการจัดกลุ่ม
- `evaluation.csv` และไฟล์ CSV สำหรับผลการทดลอง/ปรับพารามิเตอร์

กราฟสรุปจะถูกบันทึกใน `figures/` โดยสคริปต์ `plot_result.py` ทั้งนี้ ไฟล์ผลลัพธ์จะปรากฏหลังจากรันขั้นตอนที่เกี่ยวข้องแล้ว

## ข้อควรทราบ

- ค่า sampling rate ใน `preprocess.py` และ `plot_result.py` ตั้งต้นไว้ที่ 173.61 Hz ควรตรวจสอบให้ตรงกับชุดข้อมูลที่ใช้
- ข้อมูล EEG เป็นข้อมูลเพื่อการศึกษาและวิเคราะห์ด้วยแมชชีนเลิร์นนิง ไม่ใช่เครื่องมือวินิจฉัยทางการแพทย์
