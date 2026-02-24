package dg.bm.pocwhisper

import android.Manifest
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.k2fsa.sherpa.onnx.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.atomic.AtomicBoolean



class MainActivity : ComponentActivity() {

    private var recognizer: OfflineRecognizer? = null
    private var vad: Vad? = null
    private var tts: OfflineTts? = null

    // Audio
    private val sampleRate = 16000
    private val channelConfig = AudioFormat.CHANNEL_IN_MONO
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT
    private val frameSize = 512

    // Control
    private val isServiceRunning = AtomicBoolean(false)
    private val isTtsPlaying = AtomicBoolean(false) // <--- NUEVO: gate para evitar traslape
    private var audioRecord: AudioRecord? = null
    private var assistantJob: Job? = null

    // UI
    private val transcriptionList = mutableStateListOf<String>()
    private var statusMessage = mutableStateOf("Inactivo")

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted: Boolean ->
            if (isGranted) initSherpaEngine()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)


        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        } else {
            initSherpaEngine()
        }

        setContent {
            MaterialTheme {
                MainScreen(
                    transcriptions = transcriptionList,
                    status = statusMessage.value,
                    onToggleClick = { toggleAssistant() }
                )
            }
        }
    }

    override fun onDestroy() {
        stopAssistant()
        tts?.release()
        super.onDestroy()
    }

    private fun copyAssets(path: String) {
        val assetManager = assets
        val assetsList = assetManager.list(path) ?: return
        if (assetsList.isEmpty()) {
            val outFile = File(filesDir, path)
            if (outFile.exists()) return
            outFile.parentFile?.mkdirs()
            assetManager.open(path).use { input ->
                FileOutputStream(outFile).use { output ->
                    input.copyTo(output)
                }
            }
        } else {
            val dir = File(filesDir, path)
            dir.mkdirs()
            for (asset in assetsList) {
                copyAssets("$path/$asset")
            }
        }
    }

    private fun initSherpaEngine() {
        val assetManager = assets
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                withContext(Dispatchers.Main) { statusMessage.value = "Cargando Motores..." }
                Log.d("MrAgent", "Iniciando carga...")

                // 1) Whisper offline (ES)
                val whisperConfig = OfflineWhisperModelConfig().apply {
                    encoder = "sherpa-onnx-whisper-base/base-encoder.int8.onnx"
                    decoder = "sherpa-onnx-whisper-base/base-decoder.int8.onnx"
                    language = "es"
                }

                val modelConfig = OfflineModelConfig().apply {
                    whisper = whisperConfig
                    modelType = "whisper"
                    tokens = "sherpa-onnx-whisper-base/base-tokens.txt"
                    numThreads = 2
                    debug = false
                }

                val config = OfflineRecognizerConfig().apply {
                    featConfig = FeatureConfig(sampleRate = 16000, featureDim = 80)
                    this.modelConfig = modelConfig
                }

                recognizer = OfflineRecognizer(assetManager, config)
                Log.d("MrAgent", "Whisper Cargado")

                // 2) Silero VAD
                val sileroConfig = SileroVadModelConfig(
                    model = "vad/silero_vad.onnx",
                    threshold = 0.5f,
                    minSpeechDuration = 0.25f,
                    minSilenceDuration = 0.8f,
                    windowSize = 512
                )

                val vadConfig = VadModelConfig().apply {
                    sileroVadModelConfig = sileroConfig
                    sampleRate = 16000
                    numThreads = 1
                    debug = true
                }

                vad = Vad(assetManager, vadConfig)
                Log.d("MrAgent", "Silero VAD Cargado")

                // 3) TTS Piper (Claude-high-int8)
                val ttsModelDir = "piper_models/vits-piper-es_MX-claude-high-int8"
                copyAssets(ttsModelDir)
                val modelFolder = File(filesDir, ttsModelDir)

                val vitsConfig = OfflineTtsVitsModelConfig().apply {
                    model = "${modelFolder.absolutePath}/es_MX-claude-high.onnx"
                    tokens = "${modelFolder.absolutePath}/tokens.txt"
                    dataDir = "${modelFolder.absolutePath}/espeak-ng-data"
                    noiseScale = 0.667f
                    noiseScaleW = 0.8f
                    lengthScale = 1.0f
                    lexicon = ""
                }

                val ttsConfig = OfflineTtsConfig().apply {
                    model = OfflineTtsModelConfig().apply {
                        vits = vitsConfig
                        numThreads = 2
                    }
                }

                // Se pasa null como AssetManager para forzar el uso de paths de archivos
                tts = OfflineTts(null, ttsConfig)
                Log.d("MrAgent", "TTS Cargado Correctamente")

                withContext(Dispatchers.Main) { statusMessage.value = "Listo (VAD Activo)" }

            } catch (e: Exception) {
                Log.e("MrAgent", "Error Carga: ${e.message}", e)
                withContext(Dispatchers.Main) { statusMessage.value = "Error Carga" }
            }
        }
    }

    // NUEVO: reproduce y BLOQUEA hasta terminar; mientras tanto, el loop ignora el mic.
    private suspend fun speakTextBlocking(text: String) {
        val localTts = tts ?: return
        if (text.isBlank()) return
        if (isTtsPlaying.get()) return // evita re-entradas simples

        isTtsPlaying.set(true)
        try {
            withContext(Dispatchers.Main) { statusMessage.value = "Hablando..." }

            val audio = withContext(Dispatchers.IO) { localTts.generate(text) }
            val samples = audio.samples
            val ttsRate = audio.sampleRate

            val audioTrack = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANCE_NAVIGATION_GUIDANCE)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                        .setSampleRate(ttsRate)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build()
                )
                .setBufferSizeInBytes(samples.size * 4)
                .setTransferMode(AudioTrack.MODE_STATIC)
                .build()

            audioTrack.write(samples, 0, samples.size, AudioTrack.WRITE_BLOCKING)
            audioTrack.play()

            // Espera aproximada (suficiente para tu caso: bloquear captura mientras reproduce)
            val durationMs = (samples.size.toFloat() / ttsRate * 1000).toLong()
            delay(durationMs + 150)

            try { audioTrack.stop() } catch (_: Exception) {}
            audioTrack.release()
        } catch (e: Exception) {
            Log.e("MrAgent", "TTS Error: ${e.message}", e)
        } finally {
            isTtsPlaying.set(false)
        }
    }

    private fun toggleAssistant() {
        if (isServiceRunning.get()) stopAssistant() else startAssistantLoop()
    }

    private fun startAssistantLoop() {
        if (isServiceRunning.get()) return
        if (recognizer == null || vad == null) return
        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) return

        isServiceRunning.set(true)
        assistantJob?.cancel()

        assistantJob = lifecycleScope.launch(Dispatchers.IO) @androidx.annotation.RequiresPermission(
            android.Manifest.permission.RECORD_AUDIO
        ) {
            val localVad = vad ?: return@launch
            try {
                withContext(Dispatchers.Main) { statusMessage.value = "Escuchando..." }
                val minBuf = AudioRecord.getMinBufferSize(sampleRate, channelConfig, audioFormat)
                audioRecord = AudioRecord(
                    MediaRecorder.AudioSource.MIC,
                    sampleRate,
                    channelConfig,
                    audioFormat,
                    maxOf(minBuf, frameSize * 8)
                )
                audioRecord?.startRecording()
                localVad.reset()

                val preRoll = FloatRingBuffer((sampleRate * 0.300).toInt())
                val shortBuf = ShortArray(frameSize)
                val floatBuf = FloatArray(frameSize)
                val speechAcc = FloatAccumulator(initialCapacity = sampleRate * 2)
                var isSpeaking = false

                while (isServiceRunning.get()) {
                    val read = audioRecord?.read(shortBuf, 0, shortBuf.size) ?: 0
                    if (read <= 0) continue

                    // NUEVO: mientras el TTS está sonando, ignoramos entrada y reseteamos estado VAD/acumuladores.
                    if (isTtsPlaying.get()) {
                        if (isSpeaking) isSpeaking = false
                        localVad.reset()
                        preRoll.clear()
                        speechAcc.toFloatArrayAndReset()
                        continue
                    }

                    for (i in 0 until read) floatBuf[i] = shortBuf[i] / 32768.0f
                    preRoll.push(floatBuf, read)
                    localVad.acceptWaveform(floatBuf.copyOfRange(0, read))

                    if (localVad.isSpeechDetected()) {
                        if (!isSpeaking) {
                            isSpeaking = true
                            val pre = preRoll.snapshot()
                            if (pre.isNotEmpty()) speechAcc.append(pre)
                            withContext(Dispatchers.Main) { statusMessage.value = "Voz detectada..." }
                        }
                        speechAcc.append(floatBuf, read)
                    } else if (isSpeaking) {
                        isSpeaking = false
                        withContext(Dispatchers.Main) { statusMessage.value = "Procesando..." }
                        val toProcess = speechAcc.toFloatArrayAndReset()
                        localVad.reset()
                        preRoll.clear()
                        if (toProcess.size > 2000) {
                            // Importante: procesamos en el mismo scope IO, pero la reproducción BLOQUEA
                            // y el loop ignorará mic mientras tanto.
                            processAudio(toProcess)
                        } else {
                            withContext(Dispatchers.Main) { statusMessage.value = "Escuchando..." }
                        }
                    }
                }
            } catch (e: Exception) {
                Log.e("MrAgent", "Loop Error: ${e.message}", e)
            } finally {
                stopAssistant()
            }
        }
    }

    private fun stopAssistant() {
        if (!isServiceRunning.getAndSet(false)) return
        assistantJob?.cancel()
        assistantJob = null
        try { audioRecord?.stop(); audioRecord?.release() } catch (_: Exception) { }
        audioRecord = null
        lifecycleScope.launch(Dispatchers.Main) { statusMessage.value = "Inactivo" }
    }

    private suspend fun processAudio(samples: FloatArray) {
        val localRecognizer = recognizer ?: return
        try {
            val stream = localRecognizer.createStream()
            stream.acceptWaveform(samples, sampleRate)
            localRecognizer.decode(stream)
            val result = localRecognizer.getResult(stream)
            stream.release()

            val text = result?.text?.trim().orEmpty()

            if (text.isNotBlank()) {
                withContext(Dispatchers.Main) { transcriptionList.add(text) }

                try {
                    speakTextBlocking(text)
                    Log.d("KOOG", "Agent result: $result")
                } catch (t: Throwable) {
                    Log.e("KOOG", "Agent failed", t)
                    // NUEVO: habla de forma bloqueante (y el loop ignora el mic hasta que termina)
                    speakTextBlocking(text)
                }


            }

            withContext(Dispatchers.Main) { statusMessage.value = "Escuchando..." }
        } catch (e: Exception) {
            Log.e("MrAgent", "Error Inferencia: ${e.message}", e)
            withContext(Dispatchers.Main) { statusMessage.value = "Escuchando..." }
        }
    }
}

private class FloatRingBuffer(private val capacity: Int) {
    private val buf = FloatArray(capacity)
    private var writeIdx = 0
    private var filled = 0
    fun push(src: FloatArray, len: Int) {
        for (i in 0 until len) {
            buf[writeIdx] = src[i]
            writeIdx = (writeIdx + 1) % capacity
            if (filled < capacity) filled++
        }
    }
    fun snapshot(): FloatArray {
        val out = FloatArray(filled)
        val start = if (filled < capacity) 0 else writeIdx
        for (i in 0 until filled) out[i] = buf[(start + i) % capacity]
        return out
    }
    fun clear() { writeIdx = 0; filled = 0 }
}

private class FloatAccumulator(initialCapacity: Int) {
    private var arr = FloatArray(maxOf(1, initialCapacity))
    private var size = 0
    fun append(src: FloatArray, len: Int = src.size) {
        if (size + len > arr.size) arr = arr.copyOf(maxOf(size + len, arr.size * 2))
        System.arraycopy(src, 0, arr, size, len)
        size += len
    }
    fun toFloatArrayAndReset(): FloatArray {
        val out = arr.copyOf(size)
        size = 0
        return out
    }
}

@Composable
fun MainScreen(transcriptions: List<String>, status: String, onToggleClick: () -> Unit) {
    Scaffold(
        floatingActionButton = {
            FloatingActionButton(
                onClick = onToggleClick,
                containerColor = if (status == "Inactivo") MaterialTheme.colorScheme.primary else Color.Red
            ) {
                Text(if (status == "Inactivo") "ON" else "OFF", color = Color.White)
            }
        }
    ) { p ->
        Column(Modifier.padding(p).fillMaxSize().padding(16.dp)) {
            Card(Modifier.fillMaxWidth().padding(bottom = 16.dp)) {
                Text("Estado: $status", Modifier.padding(16.dp).align(Alignment.CenterHorizontally))
            }
            LazyColumn(Modifier.fillMaxSize(), reverseLayout = true) {
                items(transcriptions.reversed()) {
                    Card(Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                        Text(it, Modifier.padding(16.dp))
                    }
                }
            }
        }
    }
}
