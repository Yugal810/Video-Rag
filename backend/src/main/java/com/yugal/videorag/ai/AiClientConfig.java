package com.yugal.videorag.ai;

import java.net.http.HttpClient;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.web.client.RestClient;

@Configuration
class AiClientConfig {

    @Bean
    AiClient aiClient(AiServiceProperties properties) {
        HttpClient http = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1) // the Python server does not speak HTTP/2
                .connectTimeout(properties.connectTimeout())
                .build();
        JdkClientHttpRequestFactory requests = new JdkClientHttpRequestFactory(http);
        requests.setReadTimeout(properties.readTimeout());
        return new AiClient(RestClient.builder()
                .baseUrl(properties.baseUrl())
                .requestFactory(requests)
                .build());
    }
}
