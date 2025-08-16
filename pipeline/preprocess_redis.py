import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import redis
import json
import pandas as pd
import numpy as np
import re
from sklearn import preprocessing
import os

def preprocess_data(redis_key="car_data"):
    
    try:
        r = redis.Redis(host='localhost', port=6379, db=0)

    # Get the JSON data from Redis
        data_json = r.get(redis_key)

        if data_json is None:
        	print("No data found in Redis for the given key.")
        	return None

    # Convert JSON to DataFrame
        data_list = json.loads(data_json)
        output_path = "data/processed_data_redis.csv"
        feature_path="data/feature_columns_redis.txt"
        data = pd.DataFrame(data_list)
        data = data.rename(columns={"primaly_price" : "Price"})
        
        def mileageCleaning(df): 
            for idx, i in enumerate(df["Mileage"]): 
                if i == "–": 
                    df.loc[idx, "Mileage"] = None
                else: 
                    miles = i.split(" ")[0]
                    miles = miles.replace(",", "")
                    df.loc[idx, "Mileage"] = miles

            df["Mileage"] = pd.to_numeric(df["Mileage"])  
            
            df["Mileage"] = df["Mileage"].fillna(df["Mileage"].mean())

        mileageCleaning(data) 
        data["Year"] = ""
        data["Brand"] = ""
        data["Description"] = ""

        def titleCleaning(df): 
            for idx, i in enumerate(df["title"]): 
                title = i.split(" ")
                df.loc[idx, "Year"] = title[0]
                df.loc[idx, "Brand"] = title[1]
                df.loc[idx, "Description"] = " ".join(title[2:])
            
        titleCleaning(data)

        data = data.drop(["title"], axis=1)
        import re 

        data["Engine"] = data["Engine"].str.upper()

        data["Displacement"] = None
        data["Configuration"] = None
        data["Valves"] = None
        data["Fuel_Injection_System"] = None
        data["Camshaft_Arrangement"] = None
        data["Forced_Induction"] = None
        data["Horsepower"] = None
        data["Technology"] = None
        data ["Electric"] = False
        data["Hybrid"] = False

        def engineCleaning(): 
            
            displacement_pattern = re.compile(r'\d+\.\d+L')
            configuration_pattern = re.compile(r'\b(V\d+|I\d+|W\d+|H\d|V-6|V-8|I-4|I-3|H-4|V-12|H-6|I-6|V-10|I-5)\b')
            valves_pattern = re.compile(r'\b(\d+V)\b')
            fuel_injection_pattern = re.compile(r'\b(GDI|MPI|SMPI|DI|PDI|MPFI|SPFI|FLEXIBLE FUEL|DDI|PORT/DIRECT)\b')
            camshaft_pattern = re.compile(r'\b(DOHC|OHV|SOHC|HEMI|DEVCT)\b')
            forced_induction_pattern = re.compile(r'\b(TURBO|TURBOCHARGED|SUPERCHARGED|TWIN TURBO|NATURAL ASPIRATION|TURBODIESEL|TWINPOWER|SUPERCHARGER)\b')
            horsepower_pattern = re.compile(r'\b(\d+\.?\d*HP)\b')
            technology_pattern = re.compile(r'\b(TI-VCT|ECOBOOST|ECOTEC3|PZEV|DURAMAX|VORTEC|POWERSTROKE|SMARTSTREAM|PENTASTAR|TURBOMAX)\b')
            
            for idx, i in enumerate(data["Engine"]): 
                
                if "PHEV" in i or "Hybrid" in i: 
                    data.loc[idx, "Hybrid"] = True
                
                if "Electric" in i: 
                    if len(i.split()) > 2: 
                        data.loc[idx, "Hybrid"] = True 
                    else: 
                        data.loc[idx, "Electric"] = True 
                        
                else: 
                    horsepower_match = horsepower_pattern.search(i)
                    displacement_match = displacement_pattern.search(i)
                    configuration_match = configuration_pattern.search(i)
                    valves_match = valves_pattern.search(i)
                    fuel_injection_match = fuel_injection_pattern.search(i)
                    camshaft_match = camshaft_pattern.search(i)
                    forced_induction_match = forced_induction_pattern.search(i)           
                    horsepower_match = horsepower_pattern.search(i)
                    technology_match = technology_pattern.search(i)

                    if horsepower_match:
                        data.loc[idx, "Horsepower"] = horsepower_match.group()
                    
                    if displacement_match:
                        data.loc[idx, "Displacement"] = displacement_match.group()
                
                    if configuration_match:
                        
                        match = configuration_match.group()
                        
                        if match == "I-3": 
                            match = "I3"
                        elif match == "I-4": 
                            match = "I4"
                        elif match == "I-5": 
                            match = "I5"
                        elif match == "I-6": 
                            match = "I6"
                        
                        elif match == "V-6": 
                            match = "V6" 
                        elif match == "V-8": 
                            match = "V8" 
                        elif match == "V-10": 
                            match = "V10"
                        elif match == "V-12": 
                            match = "V12" 
                        
                        elif match == "H-4": 
                            match = "H4"
                        elif match == "H-6": 
                            match = "H6" 
                            
                        
                        
                        data.loc[idx, "Configuration"] = match

                    if valves_match:
                        data.loc[idx, "Valves"] = valves_match.group()

                    if fuel_injection_match:
                        data.loc[idx, "Fuel_Injection_System"] = fuel_injection_match.group()

                    if camshaft_match:
                        data.loc[idx, "Camshaft_Arrangement"] = camshaft_match.group()

                    if forced_induction_match:
                        data.loc[idx, "Forced_Induction"] = forced_induction_match.group()

                    if horsepower_match:
                        data.loc[idx, "Horsepower"] = horsepower_match.group()

                    if technology_match:
                        data.loc[idx, "Technology"] = technology_match.group()
                
        engineCleaning() 
        def isNaN(num): 
            return num != num 

        data["City_MPG"] = None
        data["Highway_MPG"] = None

        arr = []

        def mpgCleaning(): 
            for idx, i in enumerate(data["MPG"]):         
                if i != "–": 
                    if not isNaN(i): 
                        if len(str(i).split("–")) == 1: 
                            data.loc[idx, "City_MPG"] = i 
                            data.loc[idx, "Highway_MPG"] = i 
                            
                        elif len(str(i).split("–")) == 2: 
        #                     print(len(str(i).split("–")))
        #                     arr.append(len(str(i).split("–")))
                            data.loc[idx, "City_MPG"] = i.split("–")[0]
                            data.loc[idx, "Highway_MPG"] = i.split("–")[1]
                
        mpgCleaning()

        data = data.drop("MPG", axis=1)
        def fuelTypeCleaning(): 
            for idx, i in enumerate(data["Fuel type"]): 
                if i == "–": 
                    data.loc[idx, "Fuel type"] = "Unknown" 
                    
        fuelTypeCleaning()
        def driveTrainCleaning(): 
            for idx, i in enumerate(data["Drivetrain"]): 
                if i == "–": 
                    data.loc[idx, "Drivetrain"] = "Unknown" 
                
                elif i == "All-wheel Drive": 
                    data.loc[idx, "Drivetrain"] = "AWD" 
                    
                elif i == "Four-wheel Drive": 
                    data.loc[idx, "Drivetrain"] = "4WD" 
                    
                elif i == "Rear-wheel Drive": 
                    data.loc[idx, "Drivetrain"] = "RWD" 
                    
                elif i == "Front-wheel Drive": 
                    data.loc[idx, "Drivetrain"] = "FWD"
                    
        driveTrainCleaning()
        def fuelTypeCleaning(): 
            for idx, i in enumerate(data["Fuel type"]): 
                if i == "Gasoline Fuel": 
                    data.loc[idx, "Fuel type"] = "Gasoline" 
                    
                    
        fuelTypeCleaning()
        data["Fuel type"] = data["Fuel type"].fillna("Unknown") 
        # data["Displacement"] = data["Displacement"].fillna("Unknown")
        data["Configuration"] = data["Configuration"].fillna("Unknown") 
        # data["Valves"] = data["Valves"].fillna("Unknown") 
        data["Fuel_Injection_System"] = data["Fuel_Injection_System"].fillna("Unknown")
        data["Camshaft_Arrangement"] = data["Camshaft_Arrangement"].fillna("Unknown") 
        data["Forced_Induction"] = data["Forced_Induction"].fillna("Unknown") 
        # data["Horsepower"] = data["Horsepower"].fillna("Unknown") 
        data["Technology"] = data["Technology"].fillna("Unknown") 


        data["City_MPG"] = pd.to_numeric(data["City_MPG"])  
        data["City_MPG"] = data["City_MPG"].fillna(data["City_MPG"].mean())

        data["Highway_MPG"] = pd.to_numeric(data["Highway_MPG"])  
        data["Highway_MPG"] = data["Highway_MPG"].fillna(data["Highway_MPG"].mean())
        data = data.drop(["currency", "url", "VIN", "Stock #", "Electric", "Hybrid", "Engine", "Exterior color", "Interior color"], axis=1)
        for idx, i in enumerate(data["Displacement"]): 
            if i != None: 
                data.loc[idx, "Displacement"] = i[:-1] 
                
        data["Displacement"] = pd.to_numeric(data["Displacement"]) 
        data["Displacement"] = data["Displacement"].fillna(data["Displacement"].mode()[0])

        for idx, i in enumerate(data["Valves"]): 
            if i != None: 
                data.loc[idx, "Valves"] = i[:-1] 
                
        data["Valves"] = pd.to_numeric(data["Valves"]) 
        data["Valves"] = data["Valves"].fillna(data["Valves"].mode()[0])


        for idx, i in enumerate(data["Horsepower"]): 
            if i != None: 
                data.loc[idx, "Horsepower"] = i[:-2] 
                
        data["Horsepower"] = pd.to_numeric(data["Horsepower"]) 
        data["Horsepower"] = data["Horsepower"].fillna(180)

        data["Year"] = pd.to_numeric(data["Year"]) 
        num_cols = data.select_dtypes("number")
        data["Work"] = False


        arr = []

        for idx, i in enumerate(data["Fuel type"]): 
            if (i == "Diesel") & (data.loc[idx, "Drivetrain"] == "4WD") & (data.loc[idx, "Displacement"] >= 3.0) & (data.loc[idx, "Brand"] != "Cadillac"): 
                data.loc[idx, "Work"] = True

        data["Sport"] = False 
        for idx, i in enumerate(data["Description"]): 
            if 'Sport' in i: 
                data.loc[idx, "Sport"] = True 
        data["Valves/Cylinder"] = None

        for idx, i in enumerate(data["Configuration"]): 
            if i != "Unknown": 
                cylinder = int(i[1:])
                valves = data.loc[idx, "Valves"]
            
                data.loc[idx, "Valves/Cylinder"] = int(valves / cylinder)
                
        data["Valves/Cylinder"] = pd.to_numeric(data["Valves/Cylinder"])  
        data["Valves/Cylinder"] = data["Valves/Cylinder"].fillna(data["Valves/Cylinder"].median())
        data["Valves/Cylinder"].median()
        data["Avg_MPG"] = (data["City_MPG"] + data["Highway_MPG"]) / 2
        data = data.drop(["City_MPG", "Highway_MPG"], axis=1) 
        num_cols["Avg_MPG"] = (num_cols["City_MPG"] + num_cols["Highway_MPG"]) / 2
        num_cols = num_cols.drop(["City_MPG", "Highway_MPG"], axis=1) 
        continuous_data = data[["Mileage", "Price", "Horsepower", "Avg_MPG"]]
        discrete_data = pd.DataFrame()

        discrete_data.loc[:, "Year"] = pd.Categorical(data["Year"])
        discrete_data.loc[:, "Displacement"] = pd.Categorical(data["Displacement"])
        discrete_data.loc[:, "Valves"] = pd.Categorical(data["Valves"])
        discrete_data.loc[:, "Valves/Cylinder"] = pd.Categorical(data["Valves/Cylinder"])
        discrete_data["Displacement"] = discrete_data["Displacement"].astype(str)
        discrete_data["Valves"] = discrete_data["Valves"].astype(str)


        for idx, i in enumerate(discrete_data["Displacement"]):
            discrete_data.loc[idx, "Displacement"] = str(i) + "L"

        for idx, i in enumerate(discrete_data["Valves"]):
            discrete_data.loc[idx, "Valves"] = str(i) + "V"


        discrete_data["Displacement"] = pd.Categorical(discrete_data["Displacement"])
        discrete_data["Valves"] = pd.Categorical(discrete_data["Valves"])
        nominal_data = data[["Drivetrain", "Fuel type", "Transmission", "Brand", "Configuration", "Fuel_Injection_System", "Camshaft_Arrangement", "Forced_Induction", "Technology"]]
        from sklearn import preprocessing



        scaler = preprocessing.MinMaxScaler()
        d = scaler.fit_transform(continuous_data)
        scaled_con_data = pd.DataFrame(d, columns=continuous_data.columns)




        scaled_con_data['Mileage'] = (scaled_con_data['Mileage'] - scaled_con_data['Mileage'].mean()) / scaled_con_data['Mileage'].std() 
        scaled_con_data['Price'] = (scaled_con_data['Price'] - scaled_con_data['Price'].mean()) / scaled_con_data['Price'].std() 
        scaled_con_data['Horsepower'] = (scaled_con_data['Horsepower'] - scaled_con_data['Horsepower'].mean()) / scaled_con_data['Horsepower'].std() 
        scaled_con_data['Avg_MPG'] = (scaled_con_data['Avg_MPG'] - scaled_con_data['Avg_MPG'].mean()) / scaled_con_data['Avg_MPG'].std() 
        categorical = pd.concat([discrete_data, nominal_data], axis=1)
        categorical = pd.get_dummies(categorical)
        df = pd.concat([scaled_con_data, categorical], axis=1)
        
        # sample_frac=1
        # mandatory_columns = ["Mileage","Horsepower","Avg_MPG","Transmission_Manual","Price"]
        # df_sampled = df.sample(frac=sample_frac, random_state=42).reset_index(drop=True)
        # df_mandatory = df.loc[df_sampled.index, mandatory_columns].reset_index(drop=True)
        # df_sampled = df_mandatory.copy()
        
        # json_data = df_sampled.to_json(orient='records')
        json_data = df.to_json(orient='records')
        
        r.set("processed_car_data", json_data)


    # Create feature columns (excluding Price)
        features = []
        for col in df.columns:
            if col != "Price":
                clean_col = col.replace("�", "–")
                features.append(clean_col)

    # Store features into Redis as plain text (one per line)
        redis_key_features = "processed_car_features"    
        r.set(redis_key_features, json.dumps(features))
    	
    	
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        
        
        with open(feature_path, "w", encoding="utf-8") as f:
            for col in df.columns:
                if col != "Price":  
                    clean_col = col.replace("�", "–")
                    f.write(clean_col + "\n")


        print("✅ Data preprocessing completed.")
    except Exception as e:
        print("❌ Data preprocessing failed:", str(e))

if __name__ == "__main__":
    preprocess_data()
