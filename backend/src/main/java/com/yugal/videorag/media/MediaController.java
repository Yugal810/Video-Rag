package com.yugal.videorag.media;

import java.nio.file.Files;
import java.nio.file.Path;

import com.yugal.videorag.ai.AiClient;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.PositiveOrZero;
import org.springframework.core.io.FileSystemResource;
import org.springframework.core.io.Resource;
import org.springframework.http.MediaType;
import org.springframework.http.MediaTypeFactory;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
public class MediaController {

    private static final String NUMBER = "\\d+(\\.\\d+)?";

    private final AiClient ai;

    public MediaController(AiClient ai) {
        this.ai = ai;
    }

    /** Spring answers Range requests for a Resource, so the player can seek in a large file. */
    @GetMapping("/video/{id}")
    public ResponseEntity<Resource> video(@PathVariable("id") long id) {
        Path path = ai.videoPath(id);
        if (!Files.isRegularFile(path)) {
            throw new MediaNotFoundException("The video file has been moved or deleted");
        }
        Resource file = new FileSystemResource(path);
        MediaType type = MediaTypeFactory.getMediaType(file).orElse(MediaType.APPLICATION_OCTET_STREAM);
        return ResponseEntity.ok().contentType(type).body(file);
    }

    @GetMapping("/thumb/{id}")
    public ResponseEntity<byte[]> thumbnail(
            @PathVariable("id") long id,
            @RequestParam("t") @PositiveOrZero double seconds,
            @RequestParam(name = "box", required = false)
            @Pattern(regexp = NUMBER + "(," + NUMBER + "){3}", message = "must be four numbers") String box) {
        return ResponseEntity.ok().contentType(MediaType.IMAGE_JPEG).body(ai.thumbnail(id, seconds, box));
    }

    /** A short converted clip, for formats that browsers cannot play. */
    @GetMapping("/clip/{id}")
    public ResponseEntity<byte[]> clip(
            @PathVariable("id") long id,
            @RequestParam("t") @PositiveOrZero double seconds) {
        return ResponseEntity.ok().contentType(MediaType.valueOf("video/mp4")).body(ai.clip(id, seconds));
    }
}
