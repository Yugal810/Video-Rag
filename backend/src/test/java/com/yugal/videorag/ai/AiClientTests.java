package com.yugal.videorag.ai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withResourceNotFound;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withServerError;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;

import java.util.List;

import com.yugal.videorag.media.MediaNotFoundException;
import com.yugal.videorag.search.SearchHit;
import com.yugal.videorag.search.SearchMode;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.RestClient;

class AiClientTests {

    private final RestClient.Builder builder = RestClient.builder().baseUrl("http://ai");
    private final MockRestServiceServer server = MockRestServiceServer.bindTo(builder).build();
    private final AiClient client = new AiClient(builder.build());

    @Test
    void escapesTheQueryAndReadsTheReply() {
        server.expect(requestTo("http://ai/api/search?q=red%20%26%20blue%20%7Bcar%7D%2B&k=5&mode=all&video=2"))
                .andRespond(withSuccess("""
                        [{"video_id": 2, "video": "a.mp4", "t": 18.5, "t_start": 18, "t_end": 19, "hi": 19,
                          "raw": 0.3, "time": "00:00:18", "clock": null, "score": 0.9, "weak": false,
                          "sources": ["object"], "label": "car", "box": "0,0,1,1", "text": null}]
                        """, MediaType.APPLICATION_JSON));

        List<SearchHit> hits = client.search("red & blue {car}+", 5, SearchMode.ALL, 2L);

        assertThat(hits).singleElement().satisfies(hit -> {
            assertThat(hit.videoId()).isEqualTo(2);
            assertThat(hit.seconds()).isEqualTo(18.5);
            assertThat(hit.label()).isEqualTo("car");
        });
    }

    @Test
    void translatesErrors() {
        server.expect(requestTo("http://ai/clip/9?t=1.0")).andRespond(withResourceNotFound());
        server.expect(requestTo("http://ai/api/videos")).andRespond(withServerError());

        assertThatThrownBy(() -> client.clip(9, 1)).isInstanceOf(MediaNotFoundException.class);
        assertThatThrownBy(client::videos).isInstanceOf(AiServiceException.class);
    }
}
