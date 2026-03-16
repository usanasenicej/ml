import pandas as pd
import json

def preprocess_data():
    with open("data_set.json") as f:
        data = json.load(f)
    
    vulnerabilities = []
    for item in data["CVE_Items"]:  # Access CVE_Items directly
        cve_id = item["cve"]["CVE_data_meta"]["ID"]
        description = item["cve"]["description"]["description_data"][0]["value"]
        
        # Extract severity from CVSS v3 (if available)
        severity = None
        if "impact" in item and "baseMetricV3" in item["impact"]:
            severity = item["impact"]["baseMetricV3"]["cvssV3"]["baseScore"]
        
        vulnerabilities.append({"CVE_ID": cve_id, "Description": description, "Severity": severity})

    df = pd.DataFrame(vulnerabilities)
    df.dropna(inplace=True)  # Remove rows with missing severity values
    df.to_csv("processed_vulnerabilities.csv", index=False)
    
    print("Data preprocessing complete.")

preprocess_data()
