package com.yugal.videorag;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.content;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import com.yugal.videorag.ai.AiClient;
import com.yugal.videorag.ai.AiServiceException;
import com.yugal.videorag.search.SearchHit;
import com.yugal.videorag.search.SearchMode;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.context.WebApplicationContext;

@SpringBootTest
class VideoragApplicationTests {

    @Autowired
    WebApplicationContext context;

    @MockitoBean
    AiClient ai;

    MockMvc mvc;

    @BeforeEach
    void setUp() {
        mvc = MockMvcBuilders.webAppContextSetup(context).build();
    }

    @Test
    void returnsHitsInTheShapeTheWebPageExpects() throws Exception {
        when(ai.search("white car", 12, SearchMode.VISUAL, 3L)).thenReturn(List.of(new SearchHit(
                3, "gate.mp4", 17, 16, 19, "00:00:17", null, 0.98, false, List.of("object"), "car",
                "0.1,0.2,0.3,0.4", null)));

        mvc.perform(get("/api/search").param("q", " white car ").param("mode", "visual").param("video", "3"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[0].video_id").value(3))
                .andExpect(jsonPath("$[0].t").value(17.0))
                .andExpect(jsonPath("$[0].t_end").value(19.0))
                .andExpect(jsonPath("$[0].weak").value(false))
                .andExpect(jsonPath("$[0].sources[0]").value("object"));
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "/api/search", "/api/search?q=%20", "/api/search?q=car&k=0", "/api/search?q=car&k=51",
            "/api/search?q=car&mode=smell", "/api/search?q=car&video=abc",
            "/thumb/1?t=-1", "/thumb/1?t=1&box=evil", "/clip/1"})
    void rejectsBadInputWithoutCallingTheAiService(String url) throws Exception {
        mvc.perform(get(URI.create(url))).andExpect(status().isBadRequest());
        verifyNoInteractions(ai);
    }

    @Test
    void reportsWhenTheAiServiceIsDown() throws Exception {
        when(ai.search(anyString(), anyInt(), any(), any()))
                .thenThrow(new AiServiceException("The AI service failed or is not running", null));

        mvc.perform(get("/api/search").param("q", "car"))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.detail").value("The AI service failed or is not running"));
        verify(ai).search("car", 12, SearchMode.ALL, null);
    }

    @Test
    void streamsPartOfAVideo(@TempDir Path folder) throws Exception {
        Path video = Files.writeString(folder.resolve("a.mp4"), "0123456789");
        when(ai.videoPath(1)).thenReturn(video);

        mvc.perform(get("/video/1").header("Range", "bytes=2-5"))
                .andExpect(status().isPartialContent())
                .andExpect(header().string("Content-Range", "bytes 2-5/10"))
                .andExpect(content().contentType("video/mp4"))
                .andExpect(content().string("2345"));
    }

    @Test
    void missingVideoFileIsNotFound(@TempDir Path folder) throws Exception {
        when(ai.videoPath(1)).thenReturn(folder.resolve("gone.mp4"));
        mvc.perform(get("/video/1")).andExpect(status().isNotFound());
    }
}
