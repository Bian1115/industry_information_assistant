proxy_http_version 1.1;
proxy_set_header Connection "";
# 浏览器的 Origin 包含非默认端口，后端用原始 Host 和 HTTPS 协议比较来源。
proxy_set_header Host $http_host;
proxy_set_header X-Forwarded-Proto $scheme;
proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
proxy_intercept_errors off;
