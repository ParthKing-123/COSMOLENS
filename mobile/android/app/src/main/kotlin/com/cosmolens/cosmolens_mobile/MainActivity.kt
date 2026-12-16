package com.cosmolens.cosmolens_mobile

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.provider.DocumentsContract
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.io.FileOutputStream

class MainActivity : FlutterActivity() {
    companion object {
        private const val CHANNEL = "com.cosmolens.cosmolens_mobile/saf"
        private const val REQ_OPEN_TREE = 4102
    }

    private var pendingResult: MethodChannel.Result? = null

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL).setMethodCallHandler { call, result ->
            when (call.method) {
                "pickDirectoryTree" -> {
                    if (pendingResult != null) {
                        result.error("BUSY", "Another directory picker is active.", null)
                        return@setMethodCallHandler
                    }
                    pendingResult = result
                    val intent = Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).apply {
                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                        addFlags(Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION)
                    }
                    startActivityForResult(intent, REQ_OPEN_TREE)
                }
                "copyUriToCache" -> {
                    val uriStr = call.argument<String>("uri")
                    val targetName = call.argument<String>("fileName") ?: "staged.bin"
                    if (uriStr.isNullOrBlank()) {
                        result.error("INVALID_ARG", "Missing uri", null)
                        return@setMethodCallHandler
                    }
                    try {
                        val uri = Uri.parse(uriStr)
                        val outDir = File(cacheDir, "saf_stream")
                        outDir.mkdirs()
                        val safeName = targetName.replace(Regex("[^A-Za-z0-9._-]"), "_")
                        val outFile = File(outDir, "${System.currentTimeMillis()}_$safeName")
                        contentResolver.openInputStream(uri)?.use { input ->
                            FileOutputStream(outFile).use { output ->
                                val buf = ByteArray(1024 * 64)
                                while (true) {
                                    val read = input.read(buf)
                                    if (read <= 0) break
                                    output.write(buf, 0, read)
                                }
                            }
                        } ?: run {
                            result.error("OPEN_FAILED", "Could not open content URI stream", null)
                            return@setMethodCallHandler
                        }
                        result.success(outFile.absolutePath)
                    } catch (e: Exception) {
                        result.error("COPY_FAILED", e.message, null)
                    }
                }
                else -> result.notImplemented()
            }
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_OPEN_TREE) {
            val res = pendingResult ?: return
            pendingResult = null
            if (resultCode != Activity.RESULT_OK || data?.data == null) {
                res.success(null)
                return
            }
            val treeUri = data.data!!
            try {
                contentResolver.takePersistableUriPermission(
                    treeUri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION
                )
            } catch (_: SecurityException) {
            }

            try {
                val rootDocId = DocumentsContract.getTreeDocumentId(treeUri)
                val folderName = rootDocId.substringAfterLast(':').substringAfterLast('/')
                val files = mutableListOf<Map<String, Any>>()
                traverseTree(treeUri, rootDocId, "", files)
                res.success(
                    mapOf(
                        "treeUri" to treeUri.toString(),
                        "folderName" to (folderName.ifEmpty { "Selected Folder" }),
                        "files" to files
                    )
                )
            } catch (e: Exception) {
                res.error("ENUM_FAILED", e.message, null)
            }
        }
    }

    private fun traverseTree(
        treeUri: Uri,
        parentDocId: String,
        prefix: String,
        out: MutableList<Map<String, Any>>
    ) {
        val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentDocId)
        val projection = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE,
            DocumentsContract.Document.COLUMN_SIZE
        )
        contentResolver.query(childrenUri, projection, null, null, null)?.use { cursor ->
            val idIdx = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
            val nameIdx = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
            val mimeIdx = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_MIME_TYPE)
            val sizeIdx = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_SIZE)
            while (cursor.moveToNext()) {
                val docId = cursor.getString(idIdx)
                val name = cursor.getString(nameIdx) ?: continue
                val mime = cursor.getString(mimeIdx) ?: ""
                val size = if (cursor.isNull(sizeIdx)) 0L else cursor.getLong(sizeIdx)
                val relPath = if (prefix.isEmpty()) name else "$prefix/$name"
                if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                    traverseTree(treeUri, docId, relPath, out)
                } else {
                    val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId)
                    out.add(
                        mapOf(
                            "uri" to docUri.toString(),
                            "name" to name,
                            "relativePath" to relPath,
                            "sizeBytes" to size
                        )
                    )
                }
            }
        }
    }
}
