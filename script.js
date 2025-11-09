const videoElement = document.getElementById('webcam');
const canvasElement = document.getElementById('output_canvas');
const canvasCtx = canvasElement.getContext('2d');
const etiquetaEl = document.getElementById('etiqueta');
const infoDatosEl = document.getElementById('info_datos');


let modelo;
let isRecording = false;
let currentLabel = 0;
let datosEntrenamiento = [];
let etiquetasEntrenamiento = [];

const labels = [
    'Fondo', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z'
];
const numClases = labels.length;

function startRecording(label) {
    isRecording = true;
    currentLabel = label;
    console.log(`Iniciando grabación para la clase: ${labels[label]} (${label})`);
}

function stopRecording() {
    isRecording = false;
    console.log("Grabación detenida.");
}

function grabarDatos(landmarks) {
    if (!isRecording) return;
    const muneca = landmarks[0];
    const datosNormalizados = [];
    for (const hito of landmarks) {
        datosNormalizados.push(hito.x - muneca.x);
        datosNormalizados.push(hito.y - muneca.y);
        datosNormalizados.push(hito.z - muneca.z);
    }
    datosEntrenamiento.push(datosNormalizados);
    etiquetasEntrenamiento.push(currentLabel);
    infoDatosEl.innerText = `Datos grabados: ${datosEntrenamiento.length}`;
}


async function entrenarModelo() {
    if (datosEntrenamiento.length === 0) {
        alert("Primero graba algunos datos.");
        return;
    }
    etiquetaEl.innerText = "Entrenando...";

    const X_train = tf.tensor2d(datosEntrenamiento);
    const y_train_labels = tf.tensor1d(etiquetasEntrenamiento, 'int32');
    const y_train = tf.oneHot(y_train_labels, numClases);
    y_train_labels.dispose();

    modelo = tf.sequential();
    modelo.add(tf.layers.dense({ inputShape: [63], units: 128, activation: 'relu' }));
    modelo.add(tf.layers.dense({ units: 64, activation: 'relu' }));
    modelo.add(tf.layers.dense({ units: numClases, activation: 'softmax' }));

    modelo.compile({ optimizer: 'adam', loss: 'categoricalCrossentropy', metrics: ['accuracy'] });

    await modelo.fit(X_train, y_train, {
        epochs: 50, batchSize: 32, shuffle: true,
        callbacks: {
            onEpochEnd: (epoch, logs) => console.log(`Epoch ${epoch+1}: loss = ${logs.loss.toFixed(4)}`)
        }
    });
    console.log("¡Entrenamiento completado!");
    etiquetaEl.innerText = "¡Modelo listo!";
    X_train.dispose();
    y_train.dispose();
}


async function predecir(landmarks) {
    if (!modelo) return;
    const muneca = landmarks[0];
    const datosNormalizados = [];
    for (const hito of landmarks) {
        datosNormalizados.push(hito.x - muneca.x);
        datosNormalizados.push(hito.y - muneca.y);
        datosNormalizados.push(hito.z - muneca.z);
    }
    
    const tensorMano = tf.tensor2d([datosNormalizados], [1, 63]);
    const prediccion = modelo.predict(tensorMano);
    const datosPrediccion = await prediccion.data();
    const indiceMax = datosPrediccion.indexOf(Math.max(...datosPrediccion));
    const etiqueta = labels[indiceMax];
    const confianza = Math.max(...datosPrediccion).toFixed(2);

    if (etiqueta !== 'Fondo' && confianza > 0.80) {
        etiquetaEl.innerText = `${etiqueta} (${confianza})`;
    } else if (etiqueta === 'Fondo' && confianza > 0.80) {
        etiquetaEl.innerText = "---";
    }
    tensorMano.dispose();
    prediccion.dispose();
}
async function saveModel() {
    if (!modelo) {
        alert("No hay modelo para guardar. ¡Entrena primero!");
        return;
    }
    await modelo.save('localstorage://mi-modelo-senas-completo');
    console.log("Modelo guardado en localStorage");
    alert("¡Modelo guardado!");
}

async function loadModel() {
    try {
        modelo = await tf.loadLayersModel('localstorage://mi-modelo-senas-completo');
        modelo.summary();
        console.log("Modelo cargado desde localStorage");
        etiquetaEl.innerText = "Modelo cargado. ¡Listo!";
    } catch (e) {
        console.log("No se encontró un modelo guardado.", e);
        alert("No se encontró ningún modelo guardado.");
    }
}


function onResults(results) {
    console.log("onResults se está ejecutando CADA FRAME"); 

    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

    if (results.multiHandLandmarks && results.multiHandLandmarks[0]) {
        console.log("¡¡¡MANO DETECTADA!!!");

        const landmarks = results.multiHandLandmarks[0];
        
        window.drawConnectors(canvasCtx, landmarks, window.HAND_CONNECTIONS, { color: '#00FF00', lineWidth: 5 });
        window.drawLandmarks(canvasCtx, landmarks, { color: '#FF0000', lineWidth: 2 });

        grabarDatos(landmarks);
        predecir(landmarks);
    } else {
        if (modelo) {
             etiquetaEl.innerText = "---";
        } else if (etiquetaEl) {
             etiquetaEl.innerText = "Graba datos y entrena";
        }
    }
    canvasCtx.restore();
}

function inicializarApp() {
    try {
        const hands = new window.Hands({
            locateFile: (file) => {
                return `https://cdn.jsdelivr.net/npm/@mediapipe/hands@latest/${file}`;
            }
        });

        hands.setOptions({
            maxNumHands: 1,
            modelComplexity: 1,
            minDetectionConfidence: 0.5,
            minTrackingConfidence: 0.5
        });

        hands.onResults(onResults);

        const camera = new window.Camera(videoElement, {
            onFrame: async () => {
                await hands.send({ image: videoElement });
            },
            width: 640,
            height: 480
        });

        camera.start().catch(err => {
            console.error("¡ERROR FATAL AL INICIAR LA CÁMARA!", err);
            etiquetaEl.innerText = "¡ERROR DE CÁMARA!";
            alert("No se pudo iniciar la cámara. Revisa los permisos del navegador o la consola para ver el error.");
        });

        console.log("¡Aplicación lista!");
        if (etiquetaEl) etiquetaEl.innerText = "Graba datos y entrena";
        
       
        inicializarSelect();

    } catch (error) {
        console.error("Error al inicializar la aplicación:", error);
        alert("Ocurrió un error al cargar los componentes. Revisa la consola");
    }
}


function inicializarSelect() {
    const selectEl = document.getElementById('label-select');
    if (!selectEl) {
        console.error("CRÍTICO");
        return; 
    }
    labels.forEach((label, index) => {
        const option = document.createElement('option');
        option.value = index;
        option.innerText = label;
        selectEl.appendChild(option);
    });
    console.log("Menú de letras inicializado.");
}

document.addEventListener("DOMContentLoaded", inicializarApp);