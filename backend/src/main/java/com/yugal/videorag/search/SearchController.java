package com.yugal.videorag.search;

import java.util.List;

import com.yugal.videorag.ai.AiClient;
import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api")
public class SearchController {

    private final AiClient ai;

    public SearchController(AiClient ai) {
        this.ai = ai;
    }

    @GetMapping("/videos")
    public List<VideoSummary> videos() {
        return ai.videos();
    }

    @GetMapping("/search")
    public List<SearchHit> search(
            @RequestParam("q") @NotBlank @Size(max = 300) String query,
            @RequestParam(name = "k", defaultValue = "12") @Min(1) @Max(50) int limit,
            @RequestParam(name = "mode", defaultValue = "all") SearchMode mode,
            @RequestParam(name = "video", required = false) Long videoId) {
        return ai.search(query.strip(), limit, mode, videoId);
    }
}
