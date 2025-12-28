import requests
url = "http://127.0.0.1:8000/predict"

def test_iris_prediction():
    # 1. Prepare dummy data (4 features: sepal length, width, petal length, width)
    # This matches the 'features' key your server.py expects
    payload={
        "features":[5.1,3.5,1.4,0.2]
    }
    print(f"sending requests to {url}")
    try:
        response = requests.post(url,json=payload)

        if response.status_code == 200:
            result = response.json()
            print(f"response from server:{result}")
        else:
            print(f"failed status code:{response.status_code}")
            print(f"Error details:{response.text}")
    except:
        print("connection error")

if __name__=="__main__":
    test_iris_prediction()