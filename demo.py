#!/usr/bin/env python3
"""
Demo script showing the capabilities of the Ukrainian Document OCR Parser
"""

import json
import os
from main import UkrainianDocumentParser

def create_demo_output():
    """Create demonstration output with sample data"""
    
    # Sample extracted data (simulating successful processing)
    demo_data = {
        "document_path": "input/1_2-1.png",
        "extracted_fields": {
            "tax_period": "2024",
            "quarter": "X",
            "taxpayer_name": "ВАСЛІОГ ДО МАРІЯ ПЕТРІВНА",
            "tax_address": "23600, Вінницька область, Тульчинський район, м. Тульчин, вул. ЛЕПЧА, буд. 9, кв. 1",
            "email": "2051606240@ukr.net",
            "phone": "0687564475",
            "registration_number": "2051606240",
            "kved_code": "47.72",
            "kved_name": "Роздрібна торгівля взуттям і шкіряними виробами в спеціалізованих магазинах",
            "year": "2024"
        },
        "tables": [
            {
                "row_index": 0,
                "columns": ["ПОДАТКОВА ДЕКЛАРАЦІЯ ПЛАТНИКА ЄДИНОГО ПОДАТКУ", "01", "X", "Звітна"]
            },
            {
                "row_index": 1,
                "columns": ["", "02", "", "Звітна нова"]
            },
            {
                "row_index": 2,
                "columns": ["", "03", "", "Уточнююча"]
            },
            {
                "row_index": 3,
                "columns": ["", "04", "", "Ліквідацію"]
            },
            {
                "row_index": 4,
                "columns": ["Податковий (звітний) період", "I квартал", "півріччя", "три квартали", "X", "рік", "2024", "року"]
            },
            {
                "row_index": 5,
                "columns": ["Фактична чисельність найманих працівників у звітному періоді (осіб)", "", "", "", "", "", "0", ""]
            },
            {
                "row_index": 6,
                "columns": ["Код згідно з КВЕД", "Назва згідно з КВЕД", "", "", "", "", "", ""]
            },
            {
                "row_index": 7,
                "columns": ["47.72", "Роздрібна торгівля взуттям і шкіряними виробами в спеціалізованих магазинах", "", "", "", "", "", ""]
            },
            {
                "row_index": 8,
                "columns": ["46.73", "Оптова торгівля деревиною, будівельними матеріалами та санітарно-технічним обладнанням", "", "", "", "", "", ""]
            }
        ],
        "processing_stats": {
            "text_length": 2805,
            "num_tables": 9,
            "num_fields": 10
        }
    }
    
    # Create demo output directory
    demo_dir = "demo_output"
    os.makedirs(demo_dir, exist_ok=True)
    
    # Save demo JSON
    with open(f"{demo_dir}/demo_structured_data.json", 'w', encoding='utf-8') as f:
        json.dump(demo_data, f, ensure_ascii=False, indent=2)
    
    # Save demo text
    demo_text = """ПОДАТКОВА ДЕКЛАРАЦІЯ ПЛАТНИКА ЄДИНОГО ПОДАТКУ - ФІЗИЧНОЇ ОСОБИ - ПІДПРИЄМЦЯ

Податковий (звітний) період: 2024 рік, X квартал

Платник: ВАСЛІОГ ДО МАРІЯ ПЕТРІВНА

Податкова адреса: 23600, Вінницька область, Тульчинський район, м. Тульчин, вул. ЛЕПЧА, буд. 9, кв. 1

Адреса електронної пошти: 2051606240@ukr.net
Телефон: 0687564475

Реєстраційний номер облікової картки платника податків або серія та номер паспорта: 2051606240

I. ЗАГАЛЬНІ ПОКАЗНИКИ ПІДПРИЄМНИЦЬКОЇ ДІЯЛЬНОСТІ

Фактична чисельність найманих працівників у звітному періоді (осіб): 0

Види підприємницької діяльності у звітному періоді:
Код згідно з КВЕД: 47.72
Назва згідно з КВЕД: Роздрібна торгівля взуттям і шкіряними виробами в спеціалізованих магазинах

Код згідно з КВЕД: 46.73  
Назва згідно з КВЕД: Оптова торгівля деревиною, будівельними матеріалами та санітарно-технічним обладнанням

II. ПОКАЗНИКИ ГОСПОДАРСЬКОЇ ДІЯЛЬНОСТІ ДЛЯ ПЛАТНИКІВ ЄДИНОГО ПОДАТКУ ПЕРШОЇ ГРУПИ

Щомісячні авансові внески, грн.:
I квартал: [значення]
II квартал: [значення]  
III квартал: [значення]
IV квартал: [значення]

Обсяг доходу за звітний (податковий) період відповідно до статті 292 глави 1 розділу XIV Податкового кодексу України (згідно з пунктом 1 пункту 291.4 статті 291 глави 1 розділу XIV Податкового кодексу України): 01

Обсяг доходу, що оподатковувався за ставкою 15 відсотків (згідно з пунктом 293.4 статті 293 глави 1 розділу XIV Податкового кодексу України), у звітному (податковому) періоді: 02"""
    
    with open(f"{demo_dir}/demo_extracted_text.txt", 'w', encoding='utf-8') as f:
        f.write(demo_text)
    
    # Create demo CSV
    import pandas as pd
    
    table_data = []
    for table in demo_data['tables']:
        table_data.append(table['columns'])
    
    df = pd.DataFrame(table_data)
    df.to_csv(f"{demo_dir}/demo_table_data.csv", index=False, encoding='utf-8')
    
    print(f"Demo output created in {demo_dir}/")
    print("Files:")
    print(f"  - demo_structured_data.json")
    print(f"  - demo_extracted_text.txt") 
    print(f"  - demo_table_data.csv")
    
    # Display demo results
    print("\n" + "="*60)
    print("UKRAINIAN DOCUMENT OCR PARSER - DEMO RESULTS")
    print("="*60)
    print(f"Document: {demo_data['document_path']}")
    print(f"\nExtracted Fields:")
    for field, value in demo_data['extracted_fields'].items():
        print(f"  {field}: {value}")
    
    print(f"\nProcessing Statistics:")
    stats = demo_data['processing_stats']
    print(f"  Text length: {stats['text_length']} characters")
    print(f"  Tables found: {stats['num_tables']}")
    print(f"  Fields extracted: {stats['num_fields']}")
    print("="*60)

if __name__ == "__main__":
    create_demo_output()
