from flask import Flask, request, jsonify, render_template_string
import pickle
import numpy as np

# Criar app
app = Flask(__name__)

# Carregar modelo
with open('./modelo_SVM_Obesidade.pkl', 'rb') as f:
    data = pickle.load(f)

modelo = data['modelo']
scaler = data['scaler']

#HTML
HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Predição Obesidade</title>
    <style>
      body {
    font-family: 'Segoe UI', Arial, sans-serif;
    background: #1f2937;
    margin: 0;
    padding: 30px;
    text-align: center;
}

.box {
    background: #2d3748;
    width: 550px;
    margin: auto;
    padding: 30px;
    border-radius: 15px;
    box-shadow:
        0 0 20px rgba(59, 130, 246, 0.3),
        0 0 40px rgba(59, 130, 246, 0.15);
}

h2 {
     color: #ffffff;
    font-size: 32px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 25px;
    text-shadow: 0 0 10px rgba(59, 130, 246, 0.8);
}


h2::after {
    content: "";
    display: block;
    width: 120px;
    height: 3px;
    background: #3b82f6;
    margin: 10px auto 0;
    border-radius: 10px;
}

label {
    display: block;
    text-align: Center;
    color: #e5e7eb;
    font-weight: 600;
    margin: 12px 0 5px;
}

input,
select {
    width: 90%;
    padding: 12px 15px;
    margin: 6px 0;

   background: linear-gradient(
        135deg,
        #1e3a8a,
        #374151
    );

    color: white;
    option {
    background: #2d3748;
    color: white;
}

    border: 1px solid #60a5fa;
    border-radius: 10px;

    font-size: 18px;

    box-shadow:
        0 2px 8px rgba(0,0,0,0.25),
        0 0 8px rgba(96,165,250,0.15);
}

input::placeholder {
    color: #9ca3af;
}

button {
    width: 200px;
    padding: 14px;
    margin-top: 20px;

    background: #2563eb;
    color: white;

    border: none;
    border-radius: 12px;

    font-size: 16px;
    font-weight: bold;

    box-shadow:
        0 4px 12px rgba(0,0,0,0.3),
        0 0 15px rgba(37,99,235,0.4);

    cursor: pointer;
}

span {
    color: #60a5fa;
    font-weight: bold;
}

#resultado {
    color: #ffffff;
    margin-top: 20px;
    font-size: 1.2em;
}

.modal {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(0,0,0,0.7);
}

.modal-content {
    background: #2d3748;
    color: white;
    width: 400px;
    margin: 15% auto;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0 0 25px rgba(59,130,246,0.5);
}

.slider-container {
    display: flex;
    align-items: center;
    gap: 15px;
    background: #374151;
    border: 1px solid #4b5563;
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 15px;
}

input[type="range"] {
    width: 100%;
    background: transparent;
    accent-color: #3b82f6;
}


    </style>
</head>
<body>

<div class="box">
    <h2>Previsão de Obesidade</h2>

    <select id="gender">
        <option value="">Sexo</option>
        <option value="1">Masculino</option>
        <option value="0">Feminino</option>
    </select>

    <input id="age" type="number" placeholder="Idade">

    <input id="Height" type="number" placeholder="Altura. Ex: 1.76">

    <input id="Weight" type="number" placeholder="Peso">

    <select id="family_history_with_overweight">
        <option value="">Histórico familiar de obesidade?</option>
        <option value="1">Sim</option>
        <option value="0">Não</option>
    </select>

    <select id="FAVC">
        <option value="">Consumo frequente de alimentos altamente calóricos?</option>
        <option value="1">Sim</option>
        <option value="0">Não</option>
    </select>

    <label for="FCVC">Frequência de consumo de vegetais</label>
   <div class="slider-container">
    <input id="FCVC" type="range" min="1" max="3" step="0.01"
           oninput="document.getElementById('fcvc_val').innerText = this.value">
    <span id="fcvc_val">2</span>
    </div>

    <label for="NCP">Número de refeições principais</label>
    <div class="slider-container">
    <input id="NCP" type="range" min="1" max="4" step="0.01"
           oninput="document.getElementById('ncp_val').innerText = this.value">
    <span id="ncp_val">2</span>
    </div>

    <select id="CAEC">
        <option value="">Consumo de alimentos entre as refeições</option>
        <option value="0">Sempre</option>
        <option value="1">Frequentemente</option>
        <option value="2">Nunca</option>
        <option value="3">As vezes</option>
    </select>

    <select id="SMOKE">
        <option value="">Fumante?</option>
        <option value="1">Sim</option>
        <option value="0">Não</option>
    </select>

    <label for="CH2O">Consumo de água diariamente</label>
   <div class="slider-container">
    <input id="CH2O" type="range" min="1" max="3" step="0.01"
           oninput="document.getElementById('ch2o_val').innerText = this.value">
    <span id="ch2o_val">2</span>
    </div>

    <select id="SCC">
        <option value="">Monitora consumo de calorias?</option>
        <option value="1">Sim</option>
        <option value="0">Não</option>
    </select>

    <label for="FAF">Frequência de atividade física</label>
   <div class="slider-container">
    <input id="FAF" type="range" min="0" max="3" step="0.01"
           oninput="document.getElementById('faf_val').innerText = this.value">
    <span id="faf_val">2</span>
    </div>

    <label for="TUE">Tempo de uso de dispositivos tecnológicos</label>
    <div class="slider-container">
    <span>Baixo consumo</span>
    <input id="TUE" type="range" min="1" max="3" step="0.01">
    <span>Alto consumo</span>
    </div>

    <select id="CALC">
        <option value="">Consumo de álcool</option>
        <option value="0">Sempre</option>
        <option value="1">Frequentemente</option>
        <option value="2">Nunca</option>
        <option value="3">As vezes</option>
    </select>

    <select id="MTRANS">
        <option value="">Transporte utilizado</option>
        <option value="0">Automóvel</option>
        <option value="1">Bicicleta</option>
        <option value="2">Moto</option>
        <option value="3">Transporte público</option>
        <option value="4">Caminhada</option>
    </select>
    
    <button onclick="prever()">Analisar</button>

    <h3 id="resultado"></h3>
</div>

<div id="modal" class="modal">
    <div class="modal-content">
        <h2>Resultado da Previsão</h2>
        <p id="resultadoModal"></p>
        <button onclick="fecharModal()">Fechar</button>
    </div>
</div>

<script>
function prever(){

    console.log("Botão funcionando");

    let dados = [
        parseFloat(document.getElementById("gender").value),
        parseFloat(document.getElementById("age").value),
        parseFloat(document.getElementById("Height").value),
        parseFloat(document.getElementById("Weight").value),
        parseFloat(document.getElementById("family_history_with_overweight").value),
        parseFloat(document.getElementById("FAVC").value),
        parseFloat(document.getElementById("FCVC").value),
        parseFloat(document.getElementById("NCP").value),
        parseFloat(document.getElementById("CAEC").value),
        parseFloat(document.getElementById("SMOKE").value),
        parseFloat(document.getElementById("CH2O").value),
        parseFloat(document.getElementById("SCC").value),
        parseFloat(document.getElementById("FAF").value),
        parseFloat(document.getElementById("TUE").value),
        parseFloat(document.getElementById("CALC").value),
        parseFloat(document.getElementById("MTRANS").value)
    ];

    if(dados.some(isNaN)){
        document.getElementById("resultado").innerText = "Preencha todos os campos!";
        return;
    }

    fetch('/predict', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({dados:dados})
    })
    .then(r=>r.json())
    .then(d=>{

        let classes = {
        0: "Peso insuficiente",
        1: "Peso normal",
        2: "Obesidade tipo I",
        3: "Obesidade tipo II",
        4: "Obesidade tipo III",
        5: "Sobrepeso nível I",
        6: "Sobrepeso nível II"
        };

        document.getElementById("resultadoModal").innerText =
classes[d.resultado];

document.getElementById("modal").style.display = "block";
    
    });
}

function fecharModal() {
    document.getElementById("modal").style.display = "none";
}
</script>

</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML)

@app.route('/predict', methods=['POST'])
def predict():
    dados = request.json['dados']
    dados = np.array(dados).reshape(1, -1)
    dados = scaler.transform(dados)

    pred = modelo.predict(dados)

    return jsonify({'resultado': int(pred[0])})

if __name__ == "__main__":
    app.run()