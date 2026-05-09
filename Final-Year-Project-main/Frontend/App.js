import { useState } from 'react';
import { StyleSheet, Text, View, TextInput, ScrollView, Alert, ActivityIndicator, TouchableOpacity, KeyboardAvoidingView, Platform, Image } from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import axios from 'axios';

export default function App() {
  const [image, setImage] = useState(null);
  const [temp, setTemp] = useState('');
  const [humidity, setHumidity] = useState('');
  const [ipAddress, setIpAddress] = useState('10.241.57.236'); // Default to your PC's IP
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const pickImage = async () => {
    let result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ImagePicker.MediaTypeOptions.Images,
      allowsEditing: true,
      aspect: [4, 3],
      quality: 1,
    });

    if (!result.canceled) {
      setImage(result.assets[0]);
      setResult(null);
    }
  };

  const takePhoto = async () => {
    const permissionResult = await ImagePicker.requestCameraPermissionsAsync();

    if (permissionResult.granted === false) {
      Alert.alert("Permission Required", "You've refused to allow this app to access your camera!");
      return;
    }

    const result = await ImagePicker.launchCameraAsync();

    if (!result.canceled) {
      setImage(result.assets[0]);
      setResult(null);
    }
  };

  const predictDisease = async () => {
    if (!image || !temp || !humidity) {
      Alert.alert("Missing Info", "Please provide image, temperature, and humidity.");
      return;
    }

    if (!ipAddress) {
      Alert.alert("Missing Info", "Please enter API IP Address.");
      return;
    }

    setLoading(true);
    const formData = new FormData();
    formData.append('image', {
      uri: image.uri,
      name: 'leaf.jpg',
      type: 'image/jpeg',
    });
    formData.append('temperature', temp);
    formData.append('humidity', humidity);

    // Construct URL
    const apiUrl = `http://${ipAddress}:8000/predict`;

    try {
      console.log(`Sending request to ${apiUrl}`);
      const response = await axios.post(apiUrl, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
        timeout: 10000,
      });
      setResult(response.data);
    } catch (error) {
      console.error(error);
      let msg = "Failed to connect.";
      if (error.response) {
        msg = `Server Error: ${error.response.status} - ${JSON.stringify(error.response.data)}`;
      } else if (error.request) {
        msg = "Network Error. Check IP and Backend connection.";
      } else {
        msg = error.message;
      }
      Alert.alert("Error", msg);
    } finally {
      setLoading(false);
    }
  };

  return (
    <KeyboardAvoidingView behavior={Platform.OS === 'ios' ? 'padding' : 'height'} style={{ flex: 1 }}>
      <ScrollView contentContainerStyle={styles.container}>
        <Text style={styles.header}>Pomegranate Doctor</Text>

        <View style={styles.section}>
          <Text style={styles.label}>Backend IP Address:</Text>
          <TextInput
            style={styles.input}
            placeholder="e.g. 192.168.1.5"
            value={ipAddress}
            onChangeText={setIpAddress}
            keyboardType="numeric"
          />
          <Text style={styles.hint}>Use 10.0.2.2 for Android Emulator, or your PC IP for physical device.</Text>
        </View>

        <View style={styles.section}>
          <Text style={styles.label}>Environment Data:</Text>
          <View style={styles.row}>
            <TextInput
              style={[styles.input, styles.halfInput]}
              placeholder="Temp (°C)"
              keyboardType="numeric"
              value={temp}
              onChangeText={setTemp}
            />
            <TextInput
              style={[styles.input, styles.halfInput]}
              placeholder="Humidity (%)"
              keyboardType="numeric"
              value={humidity}
              onChangeText={setHumidity}
            />
          </View>
        </View>

        <View style={styles.section}>
          <Text style={styles.label}>Leaf Image:</Text>
          <View style={styles.imageBox}>
            {image ? (
              <Image source={{ uri: image.uri }} style={styles.image} />
            ) : (
              <Text style={styles.placeholderText}>No Image Selected</Text>
            )}
          </View>

          <View style={styles.row}>
            <TouchableOpacity style={styles.button} onPress={pickImage}>
              <Text style={styles.buttonText}>Open Gallery</Text>
            </TouchableOpacity>
            <TouchableOpacity style={styles.button} onPress={takePhoto}>
              <Text style={styles.buttonText}>Open Camera</Text>
            </TouchableOpacity>
          </View>
        </View>

        <TouchableOpacity
          style={[styles.predictButton, loading && styles.disabledButton]}
          onPress={predictDisease}
          disabled={loading}
        >
          <Text style={styles.predictButtonText}>{loading ? "Analyzing..." : "Analyze Disease"}</Text>
        </TouchableOpacity>

        {loading && <ActivityIndicator size="large" color="#4CAF50" style={{ marginTop: 20 }} />}

        {result && (
          <View style={styles.resultContainer}>
            <Text style={styles.resultTitle}>Analysis Result</Text>

            <Text style={styles.resultLabel}>Detected Disease:</Text>
            <Text style={styles.resultValue}>{result.disease}</Text>

            <Text style={styles.resultLabel}>Confidence:</Text>
            <Text style={styles.resultValue}>{result.confidence.toFixed(2)}%</Text>

            <Text style={styles.resultLabel}>Recommended Solution:</Text>
            <Text style={styles.solutionText}>{result.solution}</Text>
          </View>
        )}
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  container: {
    padding: 20,
    backgroundColor: '#f8f9fa',
    paddingTop: 60,
    paddingBottom: 40,
  },
  header: {
    fontSize: 28,
    fontWeight: 'bold',
    marginBottom: 30,
    color: '#2E7D32',
    textAlign: 'center',
  },
  section: {
    marginBottom: 20,
    width: '100%',
  },
  label: {
    fontSize: 16,
    fontWeight: '600',
    marginBottom: 8,
    color: '#555',
  },
  input: {
    borderWidth: 1,
    borderColor: '#ddd',
    padding: 12,
    borderRadius: 8,
    backgroundColor: '#fff',
    fontSize: 16,
  },
  row: {
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  halfInput: {
    width: '48%',
  },
  hint: {
    fontSize: 12,
    color: '#999',
    marginTop: 4,
  },
  imageBox: {
    width: '100%',
    height: 250,
    backgroundColor: '#e9ecef',
    borderRadius: 12,
    justifyContent: 'center',
    alignItems: 'center',
    marginBottom: 15,
    borderWidth: 2,
    borderColor: '#dee2e6',
    borderStyle: 'dashed',
    overflow: 'hidden',
  },
  image: {
    width: '100%',
    height: '100%',
    resizeMode: 'contain',
  },
  placeholderText: {
    color: '#adb5bd',
  },
  button: {
    backgroundColor: '#4361ee',
    padding: 12,
    borderRadius: 8,
    width: '48%',
    alignItems: 'center',
  },
  buttonText: {
    color: '#fff',
    fontWeight: 'bold',
  },
  predictButton: {
    backgroundColor: '#2E7D32',
    padding: 16,
    borderRadius: 10,
    alignItems: 'center',
    marginTop: 10,
    shadowColor: "#000",
    shadowOffset: {
      width: 0,
      height: 2,
    },
    shadowOpacity: 0.25,
    shadowRadius: 3.84,
    elevation: 5,
  },
  disabledButton: {
    backgroundColor: '#a5d6a7',
  },
  predictButtonText: {
    color: '#fff',
    fontSize: 18,
    fontWeight: 'bold',
  },
  resultContainer: {
    marginTop: 30,
    padding: 20,
    backgroundColor: '#fff',
    borderRadius: 12,
    borderLeftWidth: 5,
    borderLeftColor: '#2E7D32',
    elevation: 2,
  },
  resultTitle: {
    fontSize: 22,
    fontWeight: 'bold',
    marginBottom: 15,
    color: '#2E7D32',
    textAlign: 'center',
  },
  resultLabel: {
    fontSize: 14,
    color: '#888',
    marginBottom: 2,
  },
  resultValue: {
    fontSize: 18,
    fontWeight: 'bold',
    marginBottom: 12,
    color: '#333',
  },
  solutionText: {
    fontSize: 16,
    color: '#333',
    lineHeight: 22,
    fontStyle: 'italic',
  }
});
