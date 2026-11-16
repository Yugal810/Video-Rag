package com.yugal.videorag.search;

import java.util.List;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

/** One matching event. {@code seconds} is the best moment; start and end give the whole event. */
@JsonIgnoreProperties(ignoreUnknown = true)
public record SearchHit(
        @JsonProperty("video_id") long videoId,
        String video,
        @JsonProperty("t") double seconds,
        @JsonProperty("t_start") double startSeconds,
        @JsonProperty("t_end") double endSeconds,
        String time,
        String clock,
        double score,
        boolean weak,
        List<String> sources,
        String label,
        String box,
        String text) {
}
