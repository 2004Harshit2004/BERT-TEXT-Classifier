import streamlit as st
import requests

# Set the page configuration
st.set_page_config(page_title="Bert Tweet Classifier", layout="centered")

st.title("Bert Tweet Classifier")
st.write("Enter a tweet below to classify it is about  World, Sports, Business, or Sci/Tech.")

# Text Input
tweet = st.text_area("Tweet Text", placeholder="e.g., Harshit Goswami is on vaction...")

# Button
if st.button("Classify Topic"):
    if tweet.strip():
        with st.spinner("Analyzing..."):
            try:
                # Call the FastAPI Backend
                # Note: localhost refers to your own computer
                response = requests.post("http://127.0.0.1:8000/predict", json={"text": tweet})
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # Display Results
                    st.success(f"Topic: **{data['topic']}**")
                    st.info(f"Confidence: {data['confidence']:.2%}")
                    
                    # Optional: Show all probabilities
                    with st.expander("See details"):
                        st.json(data['probabilities'])
                else:
                    st.error(f"Error: {response.status_code}")
            except requests.exceptions.ConnectionError:
                st.error("Could not connect to backend. Is FastAPI running?")
    else:
        st.warning("Please enter some text first.")