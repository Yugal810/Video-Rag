package com.yugal.videorag.ai;

import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import java.util.function.Supplier;

import com.yugal.videorag.media.MediaNotFoundException;
import com.yugal.videorag.search.SearchHit;
import com.yugal.videorag.search.SearchMode;
import com.yugal.videorag.search.VideoSummary;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.web.client.HttpClientErrorException;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;

/** Talks to the Python service that runs the detection, embedding and speech models. */
public class AiClient {

    private static final ParameterizedTypeReference<List<VideoSummary>> VIDEOS = new ParameterizedTypeReference<>() {
    };
    private static final ParameterizedTypeReference<List<SearchHit>> HITS = new ParameterizedTypeReference<>() {
    };

    private final RestClient http;

    public AiClient(RestClient http) {
        this.http = http;
    }

    public List<VideoSummary> videos() {
        return call(() -> http.get().uri("/api/videos").retrieve().body(VIDEOS));
    }

    public List<SearchHit> search(String query, int limit, SearchMode mode, Long videoId) {
        // The query goes in as a template variable so that &, + and % are escaped.
        return call(() -> http.get()
                .uri(uri -> uri.path("/api/search")
                        .queryParam("q", "{q}")
                        .queryParam("k", limit)
                        .queryParam("mode", mode.value())
                        .queryParamIfPresent("video", Optional.ofNullable(videoId))
                        .build(query))
                .retrieve()
                .body(HITS));
    }

    public Path videoPath(long videoId) {
        VideoLocation location = call(() -> http.get().uri("/internal/videos/{id}", videoId)
                .retrieve()
                .body(VideoLocation.class));
        return Path.of(location.path());
    }

    public byte[] thumbnail(long videoId, double seconds, String box) {
        return call(() -> http.get()
                .uri(uri -> uri.path("/thumb/{id}")
                        .queryParam("t", seconds)
                        .queryParamIfPresent("box", Optional.ofNullable(box))
                        .build(videoId))
                .retrieve()
                .body(byte[].class));
    }

    public byte[] clip(long videoId, double seconds) {
        return call(() -> http.get()
                .uri(uri -> uri.path("/clip/{id}").queryParam("t", seconds).build(videoId))
                .retrieve()
                .body(byte[].class));
    }

    private static <T> T call(Supplier<T> request) {
        T body;
        try {
            body = request.get();
        } catch (HttpClientErrorException.NotFound e) {
            throw new MediaNotFoundException("No such video, or nothing at that time");
        } catch (RestClientException e) {
            throw new AiServiceException("The AI service failed or is not running", e);
        }
        if (body == null) {
            throw new AiServiceException("The AI service sent an empty reply", null);
        }
        return body;
    }

    private record VideoLocation(String path) {
    }
}
