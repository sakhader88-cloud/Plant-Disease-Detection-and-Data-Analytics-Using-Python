# Plant Disease Detection & Data Analytics

## Included files
- `plantvillage_class_metadata.csv`: 38 published class-label records.
- `plantvillage_class_metadata.xlsx`: same metadata in Excel format.
- `plant_disease_analysis.py`: imports CSV and Excel, inspects, cleans, analyzes, exports clean files and creates dashboard.
- `plant_disease_dashboard.png`: dashboard based on class-label metadata.
- `Plant_Disease_Project_Presentation.pptx`: project presentation.

## Setup
```bash
pip install pandas numpy matplotlib seaborn openpyxl
```

## Run
Keep the CSV, Excel and Python script in the same folder, then:
```bash
python plant_disease_analysis.py
```

## Data source and interpretation
Class labels are parsed from the public PlantVillage label taxonomy. PlantVillage is an image classification dataset, not an original spreadsheet. This workbook is a derived class metadata table (38 rows), not a per-image record table. The dashboard reports category/class counts only, not image counts, prevalence, or disease incidence.

Dataset references:
- https://github.com/spMohanty/PlantVillage-Dataset
- https://galilai-group.github.io/stable-datasets/datasets/plant_village/

For image-level counts, download the image dataset and scan the folder-per-class structure expected by the supplied classifier project.
