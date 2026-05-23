# Tomato Leaf Disease

Dự án huấn luyện mô hình phân loại bệnh trên lá cà chua bằng transfer learning. File chính của repo là notebook [`tomato_leaf_disease_training.ipynb`](tomato_leaf_disease_training.ipynb), được viết theo luồng chạy trên Google Colab.

Notebook tải dataset từ Kaggle, khám phá dữ liệu, kiểm tra ảnh lỗi, chia train/validation/test, huấn luyện 2 mô hình CNN, đánh giá kết quả và export mô hình tốt nhất.

## Liên Kết Kaggle

- Kaggle Dataset: [Tomato Leaf Disease Merged Dataset](https://www.kaggle.com/datasets/hoangtungngo/tomato-leaf-disease-merged-dataset/data)
- Kaggle Code Notebook: [Tomato Leaf Disease Training](https://www.kaggle.com/code/hoangtungngo/tomato-leaf-disease-training)
- Kaggle Profile: [hoangtungngo](https://www.kaggle.com/hoangtungngo)

## Cấu Trúc Repo

```text
.
|-- README.md
|-- tomato_leaf_disease_training.ipynb
`-- dataset/                         # dữ liệu local, bị ignore bởi Git
```

Repo hiện chỉ có notebook huấn luyện, chưa có script inference hoặc ứng dụng triển khai riêng.

## Dataset

Notebook sử dụng dataset Kaggle:

- Kaggle dataset: `hoangtungngo/tomato-leaf-disease-merged-dataset`
- Version: `2`
- Tổng số ảnh: `19,178`
- Số lớp: `10`
- License: `CC-BY-NC-SA-4.0`

Các lớp trong dataset:

| Folder | Tên hiển thị | Số ảnh |
| --- | --- | ---: |
| `Tomato___Bacterial_spot` | Bacterial spot | 2,127 |
| `Tomato___Early_blight` | Early blight | 1,142 |
| `Tomato___healthy` | Healthy | 1,603 |
| `Tomato___Late_blight` | Late blight | 1,905 |
| `Tomato___Leaf_Mold` | Leaf mold | 1,135 |
| `Tomato___Septoria_leaf_spot` | Septoria leaf spot | 1,780 |
| `Tomato___Spider_mites Two-spotted_spider_mite` | Spider mites | 1,690 |
| `Tomato___Target_Spot` | Target spot | 1,433 |
| `Tomato___Tomato_mosaic_virus` | Mosaic virus | 1,006 |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | Yellow leaf curl virus | 5,357 |

## Luồng Xử Lý Trong Notebook

1. Cài và import thư viện cần thiết.
2. Tải dataset bằng `kagglehub`, fallback sang Kaggle CLI nếu cần.
3. Tạo dataframe chứa đường dẫn ảnh, tên file, nhãn gốc và nhãn hiển thị.
4. EDA: thống kê số ảnh theo lớp, xem ảnh mẫu và kích thước ảnh.
5. Kiểm tra ảnh lỗi bằng `PIL.Image.verify()`.
6. Tạo mapping nhãn và lưu `class_names.json`, `display_class_names.json`, `label_mapping.csv`.
7. Chia dữ liệu theo stratified split:
   - Train: `70%`
   - Validation: `15%`
   - Test: `15%`
8. Tạo pipeline `tf.data`:
   - resize ảnh về `224x224`
   - batch size `32`
   - shuffle train set
   - prefetch bằng `tf.data.AUTOTUNE`
9. Huấn luyện 2 mô hình transfer learning.
10. Đánh giá trên train/validation/test.
11. Chọn mô hình tốt nhất theo validation macro F1, sau đó validation accuracy và balanced accuracy.
12. Lưu mô hình tốt nhất cùng mapping nhãn.

## Mô Hình

| ID | Mục đích | Backbone | Dropout | Fine-tune |
| --- | --- | --- | ---: | ---: |
| `efficientnetv2s_strong` | Mô hình mạnh hơn | `EfficientNetV2S` | `0.35` | 80 layer cuối |
| `mobilenetv3small_light` | Mô hình nhẹ hơn | `MobileNetV3Small` | `0.25` | 40 layer cuối |

Cả hai mô hình đều dùng weight `imagenet`, đóng băng backbone ở giai đoạn đầu, sau đó fine-tune một phần backbone. Notebook cũng dùng data augmentation gồm flip ngang, rotation, zoom, contrast và brightness.

## Kết Quả Thực Nghiệm

Kết quả chạy notebook hiện tại cho thấy `EfficientNetV2S strong` là mô hình tốt nhất, được chọn theo validation macro F1.

| Model | Split | Loss | Accuracy | Balanced Accuracy | Top-3 Accuracy | Macro F1 | ROC-AUC Macro OVR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EfficientNetV2S strong | Train | 0.0550 | 0.9826 | 0.9849 | 0.9996 | 0.9826 | 0.9998 |
| EfficientNetV2S strong | Validation | 0.1157 | 0.9663 | 0.9685 | 0.9958 | 0.9646 | 0.9991 |
| EfficientNetV2S strong | Test | 0.0881 | 0.9718 | 0.9731 | 0.9983 | 0.9698 | 0.9995 |
| MobileNetV3Small light | Train | 0.1446 | 0.9520 | 0.9485 | 0.9973 | 0.9457 | 0.9988 |
| MobileNetV3Small light | Validation | 0.1974 | 0.9402 | 0.9381 | 0.9930 | 0.9332 | 0.9977 |
| MobileNetV3Small light | Test | 0.1729 | 0.9416 | 0.9354 | 0.9948 | 0.9332 | 0.9981 |

Tóm tắt:

- Best model: `EfficientNetV2S strong`
- Validation accuracy: `0.9663`
- Validation macro F1: `0.9646`
- Test accuracy: `0.9718`
- Test macro F1: `0.9698`
- Notebook đánh giá fit quality là ổn định: train/validation/test gap nhỏ, chưa thấy dấu hiệu overfitting rõ rệt.

## Cấu Hình Huấn Luyện Chính

| Tham số | Giá trị |
| --- | ---: |
| Image size | `224x224` |
| Batch size | `32` |
| Seed | `42` |
| Head epochs | `8` |
| Fine-tune epochs | `12` |
| Head learning rate | `1e-3` |
| Fine-tune learning rate | `1e-5` |
| Quick run | `False` |
| Quick run samples/class | `80` |

Nếu Colab bị thiếu RAM, giảm `BATCH_SIZE` xuống `16`. Nếu chỉ muốn chạy thử nhanh, đổi `QUICK_RUN = True`.

## Cách Chạy

Khuyến nghị chạy trên Google Colab với GPU.

1. Mở [`tomato_leaf_disease_training.ipynb`](tomato_leaf_disease_training.ipynb).
2. Chạy lần lượt các cell từ trên xuống.
3. Cell đầu sẽ cài các package:

```python
!pip -q install kagglehub kaggle scikit-learn seaborn
```

Notebook còn sử dụng `tensorflow`, `keras`, `pandas`, `numpy`, `matplotlib`, `Pillow` và `scikit-learn`. Trên Colab, phần lớn các thư viện này thường đã có sẵn.

Nếu chạy local, có thể cài nhanh:

```bash
pip install tensorflow kagglehub kaggle scikit-learn seaborn pandas numpy matplotlib pillow
```

Lưu ý: `OUTPUT_DIR` trong notebook đang là:

```python
OUTPUT_DIR = Path("/content/tomato_leaf_outputs")
```

Nếu chạy ngoài Colab, nên đổi đường dẫn này sang thư mục local phù hợp.

## Output

Sau khi chạy notebook, các file kết quả được lưu vào `/content/tomato_leaf_outputs`:

```text
tomato_leaf_outputs/
|-- class_names.json
|-- display_class_names.json
|-- label_mapping.csv
|-- train_split.csv
|-- val_split.csv
|-- test_split.csv
|-- all_model_metrics.csv
|-- fit_quality_review.csv
|-- train_val_test_metric_comparison.png
|-- efficientnetv2s_strong/
|   |-- best_val_loss.keras
|   |-- training_log.csv
|   |-- *_classification_report.csv
|   `-- *_confusion_matrix*.png
|-- mobilenetv3small_light/
|   |-- best_val_loss.keras
|   |-- training_log.csv
|   |-- *_classification_report.csv
|   `-- *_confusion_matrix*.png
`-- best_model/
    |-- <best_model_name>.keras
    |-- class_names.json
    |-- display_class_names.json
    |-- label_mapping.csv
    |-- best_model_selection_metrics.csv
    `-- best_model_metrics.csv
```

## Metrics Được Theo Dõi

Notebook đánh giá mô hình bằng các chỉ số:

- loss
- accuracy
- balanced accuracy
- top-3 accuracy
- macro precision, recall, F1
- weighted precision, recall, F1
- ROC-AUC one-vs-rest
- log loss
- classification report
- confusion matrix thường và normalized confusion matrix
