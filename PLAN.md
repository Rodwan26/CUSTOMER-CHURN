# Customer Churn — خطة المشروع وإعادة الهيكلة

## التاريخ: 2026-05-25

---

## المشكلة
التنبؤ بترك العملاء للشركة (Churn) بناءً على بيانات الحساب والخدمات.

## البيانات
- `data/dirty_data.csv` — 7093 صف، 21 عمود (بيانات تحتوي أخطاء مصطنعة)
- `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` — البيانات الأصلية (7043 صف)

## المعمارية

```
Customer-Churn/
├── src/              # كود Python قابل لإعادة الاستخدام
│   ├── config.py     # التكوين والمسارات
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── features.py   # Preprocessing (Scaler + OHE)
│   ├── models.py     # تدريب + GridSearch + حفظ
│   ├── visualize.py  # جميع دوال الرسم
│   └── utils.py      # دوال مساعدة
├── scripts/          # سكريبتات التشغيل
│   ├── train.py      # تدريب كامل
│   └── predict.py    # تنبؤ
├── notebooks/        # للاستكشاف والتوثيق
│   └── codetrue.ipynb
├── models/           # النماذج المدربة (.joblib)
├── reports/figures/  # الرسومات
├── tests/            # اختبارات
├── config.yaml       # باراميترات مركزية
└── requirements.txt
```

## سير العمل

```
raw CSV → data_loader → data_cleaning → features (split + preprocess)
                                                      ↓
                                               models (LogisticRegression
                                                       RandomForest+GridSearch
                                                       XGBoost)
                                                      ↓
                                               save best_model.joblib
                                                      ↓
                                               predict.py → نتائج
```

## النتائج
- أفضل Recall لـ Churn=1: ~75% (XGBoost)
- أفضل ROC-AUC: ~0.82
- أهم الميزات: Contract, tenure, TotalCharges, MonthlyCharges

## التحديثات القادمة (اختياري)
- [ ] إضافة SHAP لتفسير النموذج
- [ ] API باستخدام FastAPI
- [ ] Docker للنشر
- [ ] CI/CD pipeline
