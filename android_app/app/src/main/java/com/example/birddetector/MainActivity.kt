package com.example.birddetector

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import org.tensorflow.lite.Interpreter
import java.io.BufferedReader
import java.io.FileInputStream
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

class MainActivity : AppCompatActivity() {

    private lateinit var tflite: Interpreter
    private var labels = listOf<String>()

    private lateinit var imageView: ImageView
    private lateinit var textPrediction: TextView

    // Cámara
    private val takePicture = registerForActivityResult(ActivityResultContracts.TakePicturePreview()) { bitmap: Bitmap? ->
        if (bitmap != null) {
            imageView.setImageBitmap(bitmap)

            // Preprocesamiento
            val croppedBitmap = centerCropBitmap(bitmap)
            val resizedBitmap = Bitmap.createScaledBitmap(croppedBitmap, 224, 224, true)

            // Clasificar
            classifyImage(resizedBitmap)
        }
    }

    // Galería
    private val pickGallery = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            val inputStream = contentResolver.openInputStream(uri)
            val bitmap = BitmapFactory.decodeStream(inputStream)
            imageView.setImageBitmap(bitmap)

            // Preprocesamiento
            val croppedBitmap = centerCropBitmap(bitmap)
            val resizedBitmap = Bitmap.createScaledBitmap(croppedBitmap, 224, 224, true)

            // Clasificación
            classifyImage(resizedBitmap)
        }
    }

    // Permisos de cámara
    private val requestCameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
        if (isGranted) {
            takePicture.launch(null)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imageView = findViewById(R.id.imageView)
        textPrediction = findViewById(R.id.textPrediction)
        val btnCamera = findViewById<Button>(R.id.btnCamera)
        val btnGallery = findViewById<Button>(R.id.btnGallery)

        // Cargar el modelo
        loadModelAndLabels()

        // Botón para cámara
        btnCamera.setOnClickListener {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                takePicture.launch(null)
            } else {
                requestCameraPermission.launch(Manifest.permission.CAMERA)
            }
        }

        // Botón para galería
        btnGallery.setOnClickListener {
            pickGallery.launch("image/*") // Filtramos para que solo deje elegir imágenes
        }
    }

    private fun loadModelAndLabels() {
        val reader = BufferedReader(InputStreamReader(assets.open("labels.txt")))
        labels = reader.readLines()
        reader.close()

        val fileDescriptor = assets.openFd("bird_220_transfer_model.tflite")
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        val modelBuffer = fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)

        tflite = Interpreter(modelBuffer)
    }

    // Preprocesamiento
    private fun classifyImage(bitmap: Bitmap) {
        // Preparar el espacio en memoria
        val byteBuffer = ByteBuffer.allocateDirect(4 * 224 * 224 * 3)
        byteBuffer.order(ByteOrder.nativeOrder())

        // Extraer colores
        val intValues = IntArray(224 * 224)
        bitmap.getPixels(intValues, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)

        // Extraer pixeles
        var pixel = 0
        for (i in 0 until 224) {
            for (j in 0 until 224) {
                val valInt = intValues[pixel++]
                // Solo extraemos Rojo, Verde y Azul y los pasamos como Float (de 0.0 a 255.0)
                byteBuffer.putFloat(((valInt shr 16) and 0xFF).toFloat()) // Red
                byteBuffer.putFloat(((valInt shr 8) and 0xFF).toFloat())  // Green
                byteBuffer.putFloat((valInt and 0xFF).toFloat())          // Blue
            }
        }

        // Correr modelo
        val output = Array(1) { FloatArray(200) }
        tflite.run(byteBuffer, output)

        // Analizar resultados
        val probabilities = output[0]

        // Lista de predicciones
        val sortedResults = probabilities.indices
            .map { Pair(it, probabilities[it]) }
            .sortedByDescending { it.second }

        // 3 mejores resultados
        val top1Name = labels[sortedResults[0].first]
        val top1Conf = (sortedResults[0].second * 100).toInt()

        val top2Name = labels[sortedResults[1].first]
        val top2Conf = (sortedResults[1].second * 100).toInt()

        val top3Name = labels[sortedResults[2].first]
        val top3Conf = (sortedResults[2].second * 100).toInt()

        if (top1Conf > 5) {
            textPrediction.text = """
                1. $top1Name ($top1Conf%)
                2. $top2Name ($top2Conf%)
                3. $top3Name ($top3Conf%)
            """.trimIndent()
        } else {
            textPrediction.text = "Resultados muy bajos:\n1. $top1Name ($top1Conf%)"
        }
    }

    // Obtener centro recortado
    private fun centerCropBitmap(bitmap: Bitmap): Bitmap {
        val width = bitmap.width
        val height = bitmap.height

        // Salir si ya es un cuadrado
        if (width == height) return bitmap

        // Encontrar lado más corto
        val size = Math.min(width, height)

        val xOffset = (width - size) / 2
        val yOffset = (height - size) / 2

        return Bitmap.createBitmap(bitmap, xOffset, yOffset, size, size)
    }

    override fun onDestroy() {
        super.onDestroy()
        tflite.close()
    }
}